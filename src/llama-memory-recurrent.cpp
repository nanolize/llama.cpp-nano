#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

static const llama_pos POS_MAX = std::numeric_limits<llama_pos>::max();

// a negative bound is open
static void open_range(llama_pos & p0, llama_pos & p1) {
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = POS_MAX;
    }
}

// takes seq_id off its tail cell, which is freed once no sequence is left on it
static void seq_detach(llama_memory_recurrent & mem, llama_seq_id seq_id) {
    int32_t & tail = mem.cells[seq_id].tail;
    if (tail < 0) {
        return;
    }

    auto & cell = mem.cells[tail];
    cell.seq_id.erase(seq_id);
    tail = -1;

    if (cell.is_empty()) {
        cell.pos = -1;
        cell.src = -1;
        mem.used--;
    }
}

// the tail cell of seq_id if its position is in [p0, p1)
static llama_memory_recurrent::mem_cell * tail_in_range(llama_memory_recurrent & mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    open_range(p0, p1);

    if (seq_id < 0 || (uint32_t) seq_id >= mem.size || mem.cells[seq_id].tail < 0) {
        return nullptr;
    }

    auto & cell = mem.cells[mem.cells[seq_id].tail];
    return cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1 ? &cell : nullptr;
}

static size_t tensors_nbytes(const std::vector<ggml_tensor *> & tensors) {
    size_t res = 0;
    for (const ggml_tensor * t : tensors) {
        if (t != nullptr) {
            res += ggml_nbytes(t);
        }
    }
    return res;
}

ggml_backend_buffer_ptr llama_memory_alloc_ctx(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;

    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, 0));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get();
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    }

    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }

    return buf;
}

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
    const layer_filter_cb & filter) :
    size(mem_size),
    n_rs_seq(n_rs_seq),
    rs_idx(n_seq_max, 0),
    rs_replay(rs_replay && n_rs_seq > 0),
    cells(mem_size),
    hparams(model.hparams),
    n_seq_max(n_seq_max),
    no_alloc(no_alloc) {
    const int32_t n_layer = hparams.n_layer();
    const bool    replay  = this->rs_replay;

    for (auto * tensors : { &r_l, &s_l, &p_l, &spk_l, &spv_l, &spgb_l }) {
        tensors->resize(n_layer);
    }

    // one context per buffer type, allocated in the order of the buffer type names
    const auto by_name = [](ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) {
        return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, decltype(by_name)> ctx_map(by_name);

    // rs_replay: columns for the pending tokens follow the conv window, and the planes are not multiplied
    const int64_t  n_pend = n_rs_seq + 1;
    const uint32_t n_rows = mem_size * (replay ? 1 : 1 + n_rs_seq);

    for (int il = 0; il < n_layer; il++) {
        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, il);
            continue;
        }

        const char * dev_name = "CPU";
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (offload) {
            ggml_backend_dev_t dev = model.dev_layer(il);
            buft     = ggml_backend_dev_buffer_type(dev);
            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, il, dev_name);

        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // up to 6 tensors per layer: r, s, the three pending rows and the PLE history
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((hparams.ple_conv_state() > 0 ? 6u : 5u)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for rs cache");
            }

            it = ctx_map.emplace(buft, ctx).first;
        }

        const auto new_rows = [&](ggml_type type, int64_t n_embd, int64_t rows, const char * name) {
            ggml_tensor * t = ggml_new_tensor_2d(it->second.get(), type, n_embd, rows);
            ggml_format_name(t, "cache_%s_l%d", name, il);
            return t;
        };

        const int64_t n_ch = hparams.n_embd_r() / std::max<int64_t>(1, hparams.ssm_d_conv - 1);

        r_l[il] = new_rows(type_r, replay ? n_ch*(hparams.ssm_d_conv - 1 + n_pend) : hparams.n_embd_r(), n_rows, "r");
        s_l[il] = new_rows(type_s, hparams.n_embd_s(), n_rows, "s");

        if (replay) {
            // k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend]
            // the gate is one value per head, or per key dim for KDA
            const bool    kda  = hparams.n_embd_head_kda != 0;
            const int64_t n_k  = kda ? (int64_t) hparams.n_embd_head_kda*hparams.n_head() : (int64_t) hparams.ssm_d_state*hparams.ssm_n_group;
            const int64_t n_v  = kda ? n_k : (int64_t) hparams.ssm_d_inner;
            const int64_t n_gb = kda ? n_k : (int64_t) hparams.ssm_dt_rank;

            spk_l[il]  = new_rows(type_s, n_k*n_pend,    mem_size, "spk");
            spv_l[il]  = new_rows(type_s, n_v*n_pend,    mem_size, "spv");
            spgb_l[il] = new_rows(type_s, n_gb*2*n_pend, mem_size, "spgb");
        }

        if (hparams.ple_conv_state() > 0 && hparams.is_ple(il)) {
            const int64_t n_win = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;

            p_l[il] = new_rows(type_r, replay ? hparams.ple_conv_state()/n_win*(n_win + n_pend) : hparams.ple_conv_state(), n_rows, "ple_r");
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_ptr buf = llama_memory_alloc_ctx(ctx.get(), buft, no_alloc, "rs cache");

        // the padding must not hold NaNs
        ggml_backend_buffer_clear(buf.get(), 0);

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);

        ctxs_bufs.emplace_back(std::move(ctx), std::move(buf));
    }

    if (is_empty() && n_rs_seq > 0) {
        // only the summary below reports it: the members keep the rollback that was asked for
        n_rs_seq  = 0;
        rs_replay = false;
        LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
    }

    const float  mib    = 1024.0f * 1024.0f;
    const size_t size_r = tensors_nbytes(r_l);
    const size_t size_s = tensors_nbytes(s_l) + tensors_nbytes(spk_l) + tensors_nbytes(spv_l) + tensors_nbytes(spgb_l);
    const size_t size_p = tensors_nbytes(p_l);

    LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq%s), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
            (float)(size_r + size_s + size_p) / mib, mem_size, n_layer, n_seq_max, n_rs_seq, rs_replay ? " replay" : "",
            ggml_type_name(type_r), (float)size_r / mib,
            ggml_type_name(type_s), (float)size_s / mib,
            ggml_type_name(type_r), (float)size_p / mib);
}

void llama_memory_recurrent::clear(bool data) {
    for (auto & cell : cells) {
        cell.pos     = -1;
        cell.src     = -1;
        cell.tail    = -1;
        cell.rs_max  = 0;
        cell.rs_pend = 0;
        cell.rs_rep  = 0;
        cell.seq_id.clear();
    }

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    set_rs_idx(-1, 0);
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    open_range(p0, p1);

    // a negative seq_id is refused here as well
    if ((uint32_t) seq_id >= n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, n_seq_max);
        return false;
    }

    if (p0 == 0 && p1 == POS_MAX) {
        set_rs_idx(seq_id, 0);
    }

    if ((uint32_t) seq_id >= size) {
        return false;
    }

    int32_t & tail = cells[seq_id].tail;
    if (tail >= 0) {
        auto & cell = cells[tail];

        // The state holds no earlier positions, so its end can only be cut off through the rollback
        // snapshots that the last ubatch left.
        if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
            if (cell.seq_id.size() > 1) {
                return false;
            }

            const llama_pos rollback = cell.pos - (p0 - 1);

            // without layers there is no state to roll back; a rollback that is still pending cannot be extended
            if (!is_empty()) {
                if (rs_idx[seq_id] != 0 || rollback > (llama_pos) cell.rs_max) {
                    return false;
                }
                if (rs_replay) {
                    cell.rs_pend -= rollback;
                    cell.rs_max   = 0;
                } else {
                    set_rs_idx(seq_id, (uint32_t) rollback);
                }
            }

            cell.pos = p0 - 1;
            return true;
        }

        if (p0 <= cell.pos && cell.pos < p1) {
            tail = -1;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        auto & cell = cells[i];
        if (cell.pos < p0 || cell.pos >= p1 || cell.seq_id.erase(seq_id) == 0 || !cell.is_empty()) {
            continue;
        }

        used--;
        cell.pos = -1;
        cell.src = -1;
        head = std::min(head, i);
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);

    if (seq_id_src == seq_id_dst || (uint32_t) seq_id_dst >= size || (uint32_t) seq_id_src >= size) {
        return;
    }

    // the destination shares the cell of the source
    seq_detach(*this, seq_id_dst);

    const int32_t tail = cells[seq_id_src].tail;
    if (tail >= 0) {
        cells[tail].seq_id.insert(seq_id_dst);
        cells[seq_id_dst].tail = tail;
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    for (uint32_t i = 0; i < size; ++i) {
        auto & cell = cells[i];

        if ((llama_seq_id) i != seq_id) {
            cell.tail = -1;
        }

        const bool keep = cell.has_seq_id(seq_id);
        cell.seq_id.clear();

        if (keep) {
            cell.seq_id.insert(seq_id);
            continue;
        }

        if (cell.pos >= 0) {
            used--;
        }
        cell.pos = -1;
        cell.src = -1;
        head = std::min(head, i);
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (auto * cell = tail_in_range(*this, seq_id, p0, p1)) {
        cell->pos += shift;
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (auto * cell = tail_in_range(*this, seq_id, p0, p1)) {
        cell->pos /= d;
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos res = POS_MAX;

    for (const auto & cell : cells) {
        if (cell.has_seq_id(seq_id)) {
            res = std::min(res, cell.pos);
        }
    }

    return res == POS_MAX ? -1 : res;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos res = -1;

    for (const auto & cell : cells) {
        if (cell.has_seq_id(seq_id)) {
            res = std::max(res, cell.pos);
        }
    }

    return res;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    for (const auto & [ctx, buf] : ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            res[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            res[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    return res;
}

bool llama_memory_recurrent::split_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool sequential,
        std::vector<llama_ubatch> & ubatches) const {
    balloc.split_reset();

    while (true) {
        llama_ubatch ubatch = embd_all ?
            balloc.split_seq(n_ubatch) :
            balloc.split_equal(n_ubatch, sequential, n_rs_seq > 0 ? n_rs_seq + 1 : 0);

        if (ubatch.n_tokens == 0) {
            break;
        }

        ubatches.push_back(std::move(ubatch)); // NOLINT
    }

    return balloc.get_n_used() >= balloc.get_n_tokens();
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    std::vector<llama_ubatch> ubatches;

    if (!split_batch(balloc, n_ubatch, embd_all, true, ubatches) || !prepare(ubatches)) {
        return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    auto cells_org = cells;
    const uint32_t used_org = used;
    const uint32_t head_org = head;

    const bool res = std::all_of(ubatches.begin(), ubatches.end(),
        [&](const llama_ubatch & ubatch) { return find_slot(ubatch); });

    cells = std::move(cells_org);
    used  = used_org;
    head  = head_org;

    return res;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    // with enough free cells before the head, fill the cache from its start again
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    GGML_ASSERT(ubatch.equal_seqs());

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;

        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }

            // a sequence that joins the cell of the first one gives up its own
            if (j > 0) {
                seq_detach(*this, seq_id);
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            for (llama_seq_id seq_id : cells[i].seq_id) {
                if (tails[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails[seq_id]);
                }
                tails[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails[i]);
            }
        }
    }
#endif

    const auto next_empty = [&](uint32_t from) {
        for (uint32_t i = 0; i < size; ++i) {
            const uint32_t c = (from + i) % size;
            if (cells[c].is_empty()) {
                return c;
            }
        }
        return from % size;
    };

    uint32_t free_cell = next_empty(head);

    int32_t lo = size - 1;
    int32_t hi = 0;

    // every sequence set needs a cell that no other sequence is on
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id[s*n_seq_tokens][0];
        int32_t & tail = cells[seq_id].tail;

        GGML_ASSERT(tail < 0 || cells[tail].has_seq_id(seq_id));

        if (tail < 0 || cells[tail].seq_id.size() != 1) {
            auto & cell = cells[free_cell];
            GGML_ASSERT(cell.is_empty());

            if (tail >= 0) {
                // leaves the shared cell with a copy of its state
                auto & shared = cells[tail];
                cell.pos     = shared.pos;
                cell.src     = shared.src;
                cell.rs_pend = shared.rs_pend;
                shared.seq_id.erase(seq_id);
                cell.seq_id.insert(seq_id);
            }

            tail = free_cell;

            // the new cell is still empty if the sequence had none
            if (s + 1 < n_seqs) {
                free_cell = next_empty(free_cell + 1);
            }
        }

        lo = std::min(lo, tail);
        hi = std::max(hi, tail);
    }

    // bring the cells of the sequence sets to [lo, lo + n_seqs), in the order of the ubatch
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const int32_t dst_id = lo + s;
        const int32_t src_id = cells[ubatch.seq_id[s*n_seq_tokens][0]].tail;
        if (dst_id == src_id) {
            continue;
        }

        auto & dst = cells[dst_id];
        auto & src = cells[src_id];

        std::swap(dst.pos,     src.pos);
        std::swap(dst.src,     src.src);
        std::swap(dst.rs_max,  src.rs_max);
        std::swap(dst.rs_pend, src.rs_pend);
        std::swap(dst.seq_id,  src.seq_id);

        // of the cell that moved out only the final state is copied, its snapshots stay behind
        if (!rs_replay) {
            src.rs_max = 0;
        }

        for (auto & cell : cells) {
            if (cell.tail == src_id) {
                cell.tail = dst_id;
            } else if (cell.tail == dst_id) {
                cell.tail = src_id;
            }
        }
    }

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t  i        = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t   cell_id  = lo + s;
        auto & cell = cells[cell_id];

        if (ubatch.n_pos == 1 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }

        cell.pos    = last_pos;
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
        if (rs_replay) {
            // replay what the last ubatch left pending, and keep this one pending if it can be rolled back
            cell.rs_rep  = cell.src >= 0 ? cell.rs_pend : 0;
            cell.rs_pend = cell.rs_max > 0 ? n_seq_tokens : 0;
        }

        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // a cell without a source reads the zero state: the first cell of the slot that nothing copies from
    std::vector<int32_t> n_refs(size, 0);
    for (const auto & cell : cells) {
        if (cell.src >= 0) {
            n_refs[cell.src]++;
        }
    }

    rs_z = -1;
    for (int32_t i = lo; i <= hi && rs_z < 0; ++i) {
        if (n_refs[i] == 0) {
            rs_z = i;
        }
    }

    for (int32_t i = lo; i <= hi; ++i) {
        auto & cell = cells[i];
        GGML_ASSERT(cell.src >= 0 || rs_z >= 0);
        cell.src0 = cell.src >= 0 ? cell.src : rs_z;
        cell.src  = i; // from now on the state is its own
    }

    head = lo;
    n    = hi - lo + 1;
    used = std::count_if(cells.begin(), cells.end(), [](const mem_cell & cell) { return !cell.is_empty(); });

    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    return ctxs_bufs.empty();
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    std::vector<uint32_t> ids;                        // the cells written
    std::vector<std::pair<uint32_t, uint32_t>> rows;  // the tensor rows of their states, as ranges [first, second)
    uint32_t n_runs = 0;                              // runs of consecutive cells

    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if (seq_id == -1 ? cell.is_empty() : !cell.has_seq_id(seq_id)) {
            continue;
        }

        // with a pending rollback the current state is in a snapshot plane
        uint32_t plane = 0;
        if (n_rs_seq != 0 && seq_id != -1) {
            GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
            plane = rs_idx[seq_id];
        } else if (n_rs_seq != 0) {
            for (const llama_seq_id s : cell.seq_id) {
                GGML_ASSERT(s >= 0 && (size_t) s < rs_idx.size());
                if (s != *cell.seq_id.begin() && rs_idx[s] != plane) {
                    GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                }
                plane = rs_idx[s];
            }
        }

        const uint32_t row = plane * size + (cell.src >= 0 ? cell.src : (int32_t) i);
        if (!rows.empty() && rows.back().second == row) {
            rows.back().second++;
        } else {
            rows.emplace_back(row, row + 1);
        }

        if (ids.empty() || ids.back() + 1 != i) {
            n_runs++;
        }
        ids.push_back(i);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && n_runs > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    const uint32_t cell_count = ids.size();
    io.write(&cell_count, sizeof(cell_count));

    for (const uint32_t i : ids) {
        const auto & cell = cells[i];
        const uint32_t n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

        io.write(&cell.pos, sizeof(cell.pos));
        io.write(&n_seq_id, sizeof(n_seq_id));

        if (n_seq_id) {
            for (const llama_seq_id s : cell.seq_id) {
                io.write(&s, sizeof(s));
            }
        }

        if (rs_replay) {
            io.write(&cell.rs_pend, sizeof(cell.rs_pend));
        }
    }

    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // layout per tensor: the type (i32) if typed, the row size (u64), the rows
    const auto write_rows = [&](ggml_tensor * t, bool typed) {
        if (t == nullptr) {
            return;
        }

        if (typed) {
            const int32_t type = t->type;
            io.write(&type, sizeof(type));
        }

        const uint64_t row_size = t->nb[1];
        io.write(&row_size, sizeof(row_size));

        for (const auto & range : rows) {
            io.write_tensor(t, range.first * row_size, (range.second - range.first) * row_size);
        }
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            write_rows(r_l[il], true);
            write_rows(p_l[il], false);
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        write_rows(s_l[il], true);
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                write_rows(t, false);
            }
        }
    }
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    // the head is where the cells were restored, if the meta data was read
    const bool     meta_read = state_read_meta(io, cell_count, seq_id);
    const uint32_t cell_head = head;

    bool res = meta_read;
    try {
        res = res && state_read_data(io, cell_count);
    } catch (...) {
        res = false;
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        throw std::runtime_error("failed to restore kv cache");
    }

    if (n_rs_seq != 0) {
        set_rs_idx(seq_id, 0);
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
        return false;
    }

    if (dest_seq_id != -1) {
        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        std::vector<uint32_t> rs_pend(cell_count, 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (rs_replay) {
                io.read(&rs_pend[i], sizeof(rs_pend[i]));
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0]   = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // the cells are expected in one block at the head
        const uint32_t last = head + cell_count - 1;
        GGML_ASSERT(last < size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[last].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[last].has_seq_id(dest_seq_id));

        for (uint32_t i = 0; i < cell_count; ++i) {
            cells[head + i].rs_pend = rs_pend[i];
            cells[head + i].rs_max  = 0;
        }
    } else {
        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            uint32_t n_seq_id;

            io.read(&cell.pos, sizeof(cell.pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }

            if (rs_replay) {
                io.read(&cell.rs_pend, sizeof(cell.rs_pend));
            }
        }

        head = 0;
        used = cell_count;
    }

    // the restored states are not to be copied from elsewhere
    for (uint32_t i = head; i < head + cell_count; ++i) {
        cells[i].src = i;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // mirrors write_rows of state_write(); what names the rows in the messages
    const char * func = __func__;
    const auto read_rows = [&](ggml_tensor * t, const char * what, bool typed, uint32_t il) {
        if (t == nullptr) {
            return true;
        }

        if (typed) {
            int32_t type_ref;
            io.read(&type_ref, sizeof(type_ref));
            if ((int32_t) t->type != type_ref) {
                LLAMA_LOG_ERROR("%s: mismatched %s type (%d != %d, layer %d)\n", func, what, (int32_t) t->type, type_ref, il);
                return false;
            }
        }

        uint64_t row_size_ref;
        io.read(&row_size_ref, sizeof(row_size_ref));
        const size_t row_size = t->nb[1];
        if (row_size != row_size_ref) {
            LLAMA_LOG_ERROR("%s: mismatched %s row size (%zu != %zu, layer %d)\n", func, what, row_size, (size_t) row_size_ref, il);
            return false;
        }

        if (cell_count) {
            io.read_tensor(t, head * row_size, cell_count * row_size);
        }

        return true;
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr && !(read_rows(r_l[il], "r", true, il) && read_rows(p_l[il], "ple", false, il))) {
            return false;
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!read_rows(s_l[il], "s", true, il)) {
            return false;
        }
    }

    if (rs_replay) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (ggml_tensor * t : { spk_l[il], spv_l[il], spgb_l[il] }) {
                if (!read_rows(t, "pending", false, il)) {
                    return false;
                }
            }
        }
    }

    return true;
}

void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    for (const auto * tensors : { &r_l, &s_l, &p_l }) {
        for (ggml_tensor * t : *tensors) {
            if (t != nullptr) {
                ggml_backend_tensor_memset(t, 0, cell_head * t->nb[1], cell_count * t->nb[1]);
            }
        }
    }
}

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    return ++i_next < ubatches.size();
}

bool llama_memory_recurrent_context::apply() {
    // an update has no ubatches, and the recurrent memory has nothing to update
    if (!ubatches.empty()) {
        mem->find_slot(ubatches[i_next]);
    }

    return true;
}

bool llama_memory_recurrent_context::get_rs_in_place() const {
    // snapshot planes, zero states and cells beyond the ubatch need the gather
    if (is_full || get_rs_snapshots() || mem->rs_z >= 0 || mem->n != get_ubatch().n_seqs) {
        return false;
    }

    // src0 is read directly: s_copy() would reset the rollback index
    for (uint32_t i = mem->head; i < mem->head + mem->n; ++i) {
        if (mem->cells[i].src0 != (int32_t) i) {
            return false;
        }
    }

    return true;
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const auto &  cell = mem->cells[i + mem->head];
    uint32_t      idx  = 0;

    if (mem->n_rs_seq != 0 && !cell.seq_id.empty()) {
        const llama_seq_id seq_id = *cell.seq_id.begin();
        if (seq_id >= 0 && (size_t) seq_id < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq_id];
            mem->rs_idx[seq_id] = 0;
        }
    }

    return (int32_t) (idx * mem->size) + cell.src0;
}
