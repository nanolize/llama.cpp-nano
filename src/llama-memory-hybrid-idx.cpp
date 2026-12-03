#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

using kpool_cells = std::vector<std::pair<llama_pos, uint32_t>>;

// the pool count of the graph: a multiple of 64 with at least one pool to spare
static uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Index of (pos, cell) in the cells of a sequence, -1 if absent. With by-order pools the index alone places
// a token: cells that share a position (the tokens of an image) differ in it.
static int64_t kpool_rank(const kpool_cells & cells, llama_pos pos, uint32_t cell) {
    const auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->first == pos && it->second == cell ? it - cells.begin() : -1;
}

// first cell at or after pos
static kpool_cells::const_iterator kpool_cell_at(const kpool_cells & cells, llama_pos pos) {
    return std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, uint32_t(0)));
}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model, no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams) {
    if (!filter_idx) {
        return;
    }

    const uint32_t head_size = model.hparams.indexer_head_size;

    // a single key head; with pools a row has indexer_kpool_row slots of the head size, the last for the pooled key
    hparams_idx.n_head_kv_arr.fill(1);
    hparams_idx.n_embd_head_k_full = head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

    // the keys are cached unrotated (they are rotated when read, after pooling), so a K-shift has to leave them alone
    hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

    // as an MLA cache, llama_kv_cache keeps no V tensors
    hparams_idx.n_embd_head_k_mla_impl = head_size;
    hparams_idx.n_embd_head_v_mla_impl = head_size;

    // the prefix is the one this message has always had
    LLAMA_LOG_INFO("operator(): creating indexer KV cache, size = %u cells\n", kv_size);

    mem_idx.reset(new llama_kv_cache(
        model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
        kv_size, n_seq_max, n_swa, swa_type,
        nullptr, filter_idx, nullptr, nullptr, "idx_"));
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    std::vector<llama_ubatch> ubatches;
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    if (!prepare_batch(balloc, n_ubatch, embd_all, ubatches, sinfos_attn)) {
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    // the indexer takes the slots of the attention cache: a search of its own could drift from them
    llama_kv_cache::slot_info_vec_t sinfos_idx;
    if (mem_idx) {
        sinfos_idx = sinfos_attn;
    }

    return std::make_unique<llama_memory_hybrid_idx_context>(
            this, std::move(sinfos_attn), std::move(sinfos_idx), std::move(ubatches));
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is valid as long as its pool is. An edit at p0 leaves the pools that end before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }
        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    // an edit at or before the first position moves it, which regroups the whole sequence
    return seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id) ? 0 : p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // the recurrent memory can refuse, so it goes first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // the recurrent state ignores the range, and a shared cell has one pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // the destination builds its layout and pools again, into the rows it shares with the source
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves cells to below p0
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    auto mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & [buft, size] : mem_idx->memory_breakdown()) {
            mb[buft] += size;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // The indexer is restored into the cells that the attention cache chose: after a restore the two caches
    // need not have the same cells free, and separate searches would then disagree.
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);

            // cells were rewritten behind the pool layout
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }
    } catch (...) {
        // attention with new cells and an indexer with old ones is a state the caches cannot get out of
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    if (seq_id < 0) {
        clear(true);
        return;
    }

    // not through seq_rm(): if the recurrent memory refused, the other two would keep the sequence
    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool    = get_kpool();
    const uint32_t n_stream = mem_idx->get_n_stream();
    const bool     unified  = n_stream == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // without a unified cache every sequence has a stream of its own
        if (!unified && s >= (llama_seq_id) n_stream) {
            sq = {};
            continue;
        }

        const auto & sp = mem_idx->get_cells(unified ? 0 : s).seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // Cells and pools before the stale position stay if the first position did not move. The common
        // cases are an append and an edit at the end (a rejected draft), which must not cost a full rebuild.
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            auto it = sp.upper_bound(sq.cells.back());
            if (stale != POS_CLEAN) {
                sq.cells.erase(kpool_cell_at(sq.cells, stale), sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
                it = sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            }
            sq.cells.insert(sq.cells.end(), it, sp.end());
            keep = sq.cells.size() == sp.size();
        }

        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        size_t j = sq.j_next;
        while (j + kpool <= sq.cells.size()) {
            // by position, a pool starts at a multiple of kpool from the first position and has no gaps
            bool is_pool = true;
            if (!get_kpool_by_order()) {
                const llama_pos p0 = sq.cells[j].first;
                is_pool = (p0 - sq.pos_min) % (llama_pos) kpool == 0;
                for (uint32_t k = 1; k < kpool && is_pool; ++k) {
                    is_pool = sq.cells[j + k].first == p0 + (llama_pos) k;
                }
            }

            if (is_pool) {
                sq.pools.push_back((uint32_t) j);
                j += kpool;
            } else {
                ++j;
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

static std::vector<uint32_t> sinfos_n_stream(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    ns_ubatch(mem->get_mem_idx() ? std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() } : std::vector<uint32_t>()),
    ctx_idx(mem->get_mem_idx() ? new llama_kv_cache_context(mem->get_mem_idx()) : nullptr) {
    if (!kpool_track()) {
        return;
    }

    // the graph is reserved for the worst case: every pool the cache can hold is scored and pooled again
    const auto *   idx        = mem->get_mem_idx();
    const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
    GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);

    kpool_st.n_pool_real = std::max(mem->kpool_layout_update().n_pool_real, uint32_t(n_pool_max));
    kpool_st.n_pool_ub   = kpool_st.n_pool_real;
    kpool_st.n_new       = kpool_st.n_pool_real;
    kpool_st.n_new_g     = std::max(kpool_st.n_new, 1u);
    i_kpool = 0;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // the update applies pending stream copies to the indexer keys as well
    ctx_idx(mem->get_mem_idx() ? mem->get_mem_idx()->init_update(lctx, optimize) : nullptr) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(sinfos_n_stream(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() ? new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches) : nullptr),
    mem_idx_stale_batch(mem->mem_idx_stale_get()) {}

bool llama_memory_hybrid_idx_context::next() {
    // the stale positions are dropped once the first ubatch has pooled them again
    if (i_next == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = ctx_idx->apply() && res;
    }

    if (res && kpool_track()) {
        mem->kpool_layout_update();
        kpool_build_state(get_ubatch());
        i_kpool = i_next;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_next < ns_ubatch.size());

    return ns_ubatch[i_next];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    // views of the whole storage: pools can be in other streams than the one of the slot
    const int64_t n_cells = k->ne[1]*k->ne[2];

    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// Marks the pools that this ubatch has to pool again: the ones it adds a token to, and in the first ubatch
// of a batch the ones a sequence edit made stale. The graph pools them from the per-token parts of their
// rows and writes each result to the row of the last member, where every later ubatch reads it. A pooled
// key that lost its pool is never cleared: it is only read through the layout.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    // index of the first pool of each sequence among all pools
    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // Sequences that share cells share the pools on them and their pooled row, so a pool is marked only for
    // the first sequence that brings its row up: the rows the graph writes stay distinct.
    const auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t n_pool = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = n_pool;
        n_pool += (uint32_t) sq.pools.size();

        const llama_pos stale = i_next == 0 ? mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        // the pools that end at or after the stale position
        const auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (size_t k = first - sq.pools.begin(); k < sq.pools.size(); ++k) {
            mark(s, k);
        }
    }
    GGML_ASSERT(n_pool == st.is_new.size());

    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    const bool     by_order = mem->get_kpool_by_order();
    const auto *   sinfo    = by_order ? &sinfos_kpool[i_next] : nullptr;
    const uint32_t n_tps    = by_order ? (uint32_t) sinfo->size() : 0; // tokens per stream

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];

        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s  = ubatch.seq_id[i][k];
            const auto &       sq = lay.seqs[s];

            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }

            // the last pool that starts at or before p, if p is within it
            const auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it != sq.pools.begin() && p <= sq.cells[*(it - 1) + kpool - 1].first) {
                mark(s, it - 1 - sq.pools.begin());
            }
        }
    }

    // A ubatch touches at most n_tokens/kpool + 1 pools per sequence. The graph is given that bound instead
    // of the count, so that it keeps its shape between ubatches, within what the cache can hold.
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound      = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(i_kpool == i_next && "k-pool state read before apply()");

    return kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    const auto * idx = mem->get_mem_idx();
    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t kpool    = mem->get_kpool();
    const uint32_t kv_size  = idx->get_size();
    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    const uint32_t n_new_g  = st.n_new_g;
    const int64_t  n_cells  = (int64_t) kv_size*idx->get_n_stream();
    const bool     by_order = mem->get_kpool_by_order();

    // rows that hold no cell: n_kv is one past the cells the graph reads
    const int32_t sentinel = (int32_t) get_idx()->get_n_kv();

    for (const ggml_tensor * t : { pool_cells, pool_idxs, pool_mask, tail_idxs, new_pool_idxs }) {
        GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
    }
    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * tidx  = (int32_t *) tail_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = nullptr;

    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
        npos = (int32_t *) new_pool_pos->data;
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the selection is n_top pools of kpool cells each, then the kpool - 1 tail cells if they are selected
    float *  smask = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0;
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        smask = (float *) sel_mask->data;
    }
    const bool sel_tail = smask != nullptr && n_sel % kpool != 0;

    // row of a cell among the cells of all streams
    const auto row_of = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // with by-order pools a token sees the pools and the tail up to its own rank in its sequence
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_next];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // The scored pools are the pools of the sequences of the ubatch, sequence by sequence; the new pools are
    // taken from the pools of all sequences.
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end; // last position of each scored pool
    pool_end.reserve(n_pool);

    // rows that hold the pooled key of a pool, which the padding of the new pools must not write
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new = 0;
    uint32_t i_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (const uint32_t j : sq.pools) {
            const auto *  members = &sq.cells[j];
            const int64_t rep     = row_of(sq, members[kpool - 1].second);

            if (!is_rep.empty()) {
                is_rep[rep] = 1;
            }

            if (st.is_new[i_all++] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) row_of(sq, members[k].second);
                }
                nrep[i_new] = rep;
                if (npos != nullptr) {
                    // sections t, y, x, t of n_new_g values each
                    const auto & ext = idx->get_cells(s).ext_get(members[0].second);
                    npos[0*n_new_g + i_new] = members[0].first;
                    npos[1*n_new_g + i_new] = ext.y;
                    npos[2*n_new_g + i_new] = ext.x;
                    npos[3*n_new_g + i_new] = members[0].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) rep;
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) members[k].second;
            }

            pool_end.push_back(members[kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(i_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // The padding of the new pools pools rows whose pooled key is never read. Each entry gets a row of its
    // own: the scatter writes the entries from several threads.
    int64_t pad_row = 0;
    for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_row) {
        while (pad_row < n_cells && is_rep[pad_row]) {
            ++pad_row;
        }
        GGML_ASSERT(pad_row < n_cells);
        std::fill_n(nidx + (size_t) i*kpool, kpool, (int32_t) pad_row);
        nrep[i] = pad_row;
    }

    // the padding of the scored pools reads a row that this ubatch wrote, so that it is finite
    {
        const auto & sq = lay.seqs[ubatch->seq_id[0][0]];
        const auto   it = kpool_cell_at(sq.cells, ubatch->pos[0]);
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);

        std::fill(pcell + pool_end.size(), pcell + n_pool, (int32_t) row_of(sq, it->second));
        std::fill(pidx + pool_end.size()*kpool, pidx + (size_t) n_pool*kpool, sentinel);
    }

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];

            // a token sees the pools of its sequence that end at or before it
            const auto     first = pool_end.begin() + seq_pool_start[s];
            const auto     last  = first + lay.seqs[s].pools.size();
            const uint32_t n_vis = by_order ?
                std::min((uint32_t) (last - first), (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(first, last, ubatch->pos[i]) - first);

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);
            std::fill_n(row + seq_pool_start[s], n_vis, keep);

            // the pools it sees take the first selection slots
            if (smask != nullptr) {
                float *      sel  = smask + (size_t) i*n_sel;
                const size_t n_on = (size_t) std::min(n_vis, n_top)*kpool;
                std::fill(sel,        sel + n_on,                0.0f);
                std::fill(sel + n_on, sel + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p  = ubatch->pos[i];
        const auto &    sq = lay.seqs[ubatch->seq_id[i][0]];

        // members of the pool at the token that is not complete yet
        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            const kpool_cells::value_type * member = nullptr;
            if (k < n_tail && by_order) {
                member = &sq.cells[rank[i] - k];
            } else if (k < n_tail) {
                const auto it = kpool_cell_at(sq.cells, p - (llama_pos) k);
                if (it != sq.cells.end() && it->first == p - (llama_pos) k) {
                    member = &*it;
                }
            }

            tidx[(size_t) i*(kpool - 1) + k] = member ? (int32_t) member->second : sentinel;

            if (sel_tail) {
                smask[(size_t) i*n_sel + (size_t) n_top*kpool + k] = member ? 0.0f : -INFINITY;
            }
        }
    }
}
