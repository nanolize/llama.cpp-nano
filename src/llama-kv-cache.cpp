#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

static const uint32_t N_KV_PAD = 256; // n_kv and n_kv_rows are multiples of this, so graphs can be reused

template <typename T>
static void write_pod(llama_io_write_i & io, const T & value) {
    io.write(&value, sizeof(value));
}

template <typename T>
static T read_pod(llama_io_read_i & io) {
    T value;
    io.read(&value, sizeof(value));
    return value;
}

// the defaults of the seq_* calls: negative bounds are open
static void norm_range(llama_pos & p0, llama_pos & p1) {
    p0 = std::max(p0, 0);

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
}

// orthonormal Walsh-Hadamard matrix of order n (a power of 2), its own inverse
static std::vector<float> hadamard_matrix(int64_t n) {
    const float val = 1.0 / sqrtf(n);

    std::vector<float> res(n*n);

    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            res[i*n + j] = std::bitset<64>(i & j).count() % 2 ? -val : val;
        }
    }

    return res;
}

// maximal runs of consecutive cells, as [from, to)
static std::vector<std::pair<uint32_t, uint32_t>> cell_runs(const std::vector<uint32_t> & idxs) {
    std::vector<std::pair<uint32_t, uint32_t>> res;

    for (const uint32_t idx : idxs) {
        if (!res.empty() && res.back().second == idx) {
            res.back().second++;
        } else {
            res.emplace_back(idx, idx + 1);
        }
    }

    return res;
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // the shared cells index the K/V tensors of the source cache, so they cannot outnumber its allocation
    if (other && kv_size != other->get_size()) {
        LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, other->get_size());
        kv_size = other->get_size();
    }

    const uint32_t n_layer = hparams.n_layer_all;

    v_heads.assign(n_stream, 0);

    v_cells.resize(n_stream);
    for (auto & cells : v_cells) {
        cells.resize(kv_size);
    }

    // one stream per sequence, or all sequences in stream 0
    seq_to_stream.resize(n_stream > 1 ? n_stream : LLAMA_MAX_SEQ);
    for (uint32_t s = 0; s < seq_to_stream.size(); ++s) {
        seq_to_stream[s] = n_stream > 1 ? s : 0;
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    // one context per buffer type, ordered by name so that the allocation order is defined
    struct buft_name_less {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_name_less> ctx_map;

    const auto track_head_size = [](int32_t & all, int32_t cur) {
        if (all == 0) {
            all = cur;
        } else if (all != cur) {
            all = -1;
        }
    };

    const bool is_mla = hparams.is_mla();

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        const int32_t il_share = share && other ? share(il) : -1;
        if (il_share >= 0) {
            kv_layer layer = other->layers[other->map_layer_ids[il_share]];

            LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                    layer.k->data, layer.v->data);

            layer.il = il;

            map_layer_ids[il] = layers.size();
            layers.push_back(std::move(layer));

            continue;
        }

        track_head_size(n_embd_head_k_all, hparams.n_embd_head_k(il));
        if (!is_mla) {
            track_head_size(n_embd_head_v_all, hparams.n_embd_head_v(il));
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = v_trans ? hparams.n_embd_v_gqa_max() : hparams.n_embd_v_gqa(il);

        auto * dev  = offload ? model.dev_layer(il) : nullptr;
        auto * buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev ? ggml_backend_dev_name(dev) : "CPU");

        auto & ctx_ptr = ctx_map[buft];
        if (!ctx_ptr) {
            ctx_ptr.reset(ggml_init({ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()), nullptr, true }));
            if (!ctx_ptr) {
                throw std::runtime_error("failed to create ggml context for kv cache");
            }
        }
        auto * ctx = ctx_ptr.get();

        kv_layer layer = { il, nullptr, nullptr, model.layers[il].k_cache_s, model.layers[il].v_cache_s, {}, {} };

        layer.k = ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream);
        ggml_format_name(layer.k, "cache_%sk_l%d", name_tag, il);

        if (!is_mla) {
            layer.v = ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream);
            ggml_format_name(layer.v, "cache_%sv_l%d", name_tag, il);
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            const auto stream_view = [&](ggml_tensor * t) {
                return t ? ggml_view_2d(ctx, t, t->ne[0], kv_size, t->nb[1], s*t->nb[2]) : nullptr;
            };

            layer.k_stream.push_back(stream_view(layer.k));
            layer.v_stream.push_back(stream_view(layer.v));
        }

        map_layer_ids[il] = layers.size();
        layers.push_back(std::move(layer));
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.count(il_reuse) > 0);

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    {
        const float mib = 1024.0f*1024.0f;

        size_t size_k = 0;
        size_t size_v = 0;
        for (const auto & layer : layers) {
            size_k += ggml_nbytes(layer.k);
            size_v += layer.v ? ggml_nbytes(layer.v) : 0;
        }

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float) (size_k + size_v)/mib, kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float) size_k/mib,
                ggml_type_name(type_v), (float) size_v/mib);
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // off for the process through the environment, or for the contexts of a model through llama_model_set_attn_rot()
        const char * env = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool disable = !model.attn_rot || (env && atoi(env) != 0);
        if (disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        const auto can_rot = [&](int32_t n_embd_head_all, ggml_type type, uint32_t n_embd_head) {
            return !disable && n_embd_head_all > 0 && ggml_is_quantized(type) && n_embd_head % 64 == 0;
        };

        // the keys of the lightning indexer are always rotated
        if (can_rot(n_embd_head_k_all, type_k, hparams.n_embd_head_k()) ||
                (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size)) {
            // K takes the largest matrix that divides the head, V the smallest (it does better with it)
            for (n_rot_k = 64; n_embd_head_k_all % (2*n_rot_k) == 0; n_rot_k *= 2) {
            }
        }

        if (can_rot(n_embd_head_v_all, type_v, hparams.n_embd_head_v())) {
            n_rot_v = 64;
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    init_rotation(name_tag);

    const char * env_debug = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = env_debug ? atoi(env_debug) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;

    const auto new_rot = [&](const kv_layer & layer, ggml_tensor * cache, uint32_t n_rot, const char * kv) -> ggml_tensor * {
        if (!n_rot || !cache) {
            return nullptr;
        }

        auto & ctx = ctx_map[ggml_backend_buffer_get_type(cache->buffer)];
        if (!ctx) {
            ctx.reset(ggml_init({ 2*layers.size()*ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for rotation matrices");
            }
        }

        auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
        ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, kv, layer.il);

        return rot;
    };

    for (auto & layer : layers) {
        layer.k_rot = new_rot(layer, layer.k, n_rot_k, "k");
        layer.v_rot = new_rot(layer, layer.v, n_rot_v, "v");
    }

    // constants, kept apart from the K/V buffers
    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (attn_rot_bufs.no_alloc) {
        return;
    }

    std::unordered_map<int64_t, std::vector<float>> hadamard;
    for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
        hadamard[n] = hadamard_matrix(n);
    }

    for (const auto & layer : layers) {
        for (auto * t : { layer.k_rot, layer.v_rot }) {
            if (t) {
                ggml_backend_tensor_set(t, hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
            }
        }
    }
}

void llama_kv_cache::head_lower(uint32_t strm, uint32_t freed) {
    v_heads[strm] = std::min(v_heads[strm], freed);
}

std::vector<uint32_t> llama_kv_cache::seq_cells(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    norm_range(p0, p1);

    std::vector<uint32_t> res;

    const auto & sp = get_cells(seq_id).seq_pos_get(seq_id);
    for (auto it = sp.lower_bound({ p0, 0 }); it != sp.end() && it->first < p1; ++it) {
        res.push_back(it->second);
    }

    return res;
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

// TODO: refactor [TAG_KV_CACHE_SHARE_CELLS] - a cache that shares the cells of `other` leaves the sequence
//       operations, the updates and the state to it

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (other) {
        return true;
    }

    // TODO: [TAG_LLAMA_SEQ_ID_NEG] negative ids other than -1
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    norm_range(p0, p1);

    if (seq_id >= 0) {
        const uint32_t strm = seq_to_stream[seq_id];

        head_lower(strm, v_cells[strm].seq_rm(seq_id, p0, p1));

        return true;
    }

    // any sequence
    for (uint32_t s = 0; s < n_stream; ++s) {
        auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.pos_in(i, p0, p1)) {
                cells.rm(i);
                head_lower(s, i);
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (other) {
        return;
    }

    const uint32_t ssrc = get_stream(seq_id_src);
    const uint32_t sdst = get_stream(seq_id_dst);

    if (ssrc == sdst) {
        // same buffers: the cells only get one more sequence
        if (seq_id_src != seq_id_dst) {
            for (const uint32_t i : seq_cells(seq_id_src, p0, p1)) {
                v_cells[ssrc].seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    const bool is_full = !(p0 > 0 && p0 + 1 < (int) get_size()) && !(p1 > 0 && p1 + 1 < (int) get_size());

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // the buffers are copied by the next update, the cells now
    sc_info.ssrc.push_back(ssrc);
    sc_info.sdst.push_back(sdst);

    const auto & src = v_cells[ssrc];
    auto       & dst = v_cells[sdst];

    dst.reset();

    for (uint32_t i = 0; i < src.size(); ++i) {
        if (!src.seq_has(i, seq_id_src)) {
            continue;
        }

        // set the position before the pending shift, then shift, so that the copy has the same shift to apply
        const llama_pos shift = src.get_shift(i);

        dst.pos_set(i, src.pos_get(i) - shift);
        dst.seq_add(i, seq_id_dst);

        if (shift != 0) {
            dst.pos_add(i, shift);
        }

        dst.ext_set(i, src.ext_get(i));
    }

    v_heads[sdst] = v_heads[ssrc];
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    if (other) {
        return;
    }

    const uint32_t strm = get_stream(seq_id);

    auto & cells = v_cells[strm];

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            head_lower(strm, i);
        }
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (other) {
        return;
    }

    const uint32_t strm = get_stream(seq_id);

    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    norm_range(p0, p1);

    if (shift == 0 || p0 == p1) {
        return;
    }

    auto & cells = v_cells[strm];

    uint32_t freed = cells.size();

    for (const uint32_t i : seq_cells(seq_id, p0, p1)) {
        if (cells.pos_add(i, shift)) {
            freed = std::min(freed, i);
        }
    }

    // the next search starts at the lowest cell that became free, else at the beginning
    v_heads[strm] = freed != cells.size() ? freed : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (other) {
        return;
    }

    auto & cells = v_cells[get_stream(seq_id)];

    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    if (d == 1) {
        return;
    }

    for (const uint32_t i : seq_cells(seq_id, p0, p1)) {
        cells.pos_div(i, d);
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    return other ? other->seq_pos_min(seq_id) : get_cells(seq_id).seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    return other ? other->seq_pos_max(seq_id) : get_cells(seq_id).seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto res = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        res[buft] += size;
    }

    return res;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    balloc.split_reset();

    std::vector<llama_ubatch> ubatches;

    while (true) {
        auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
                    : embd_all      ? balloc.split_seq(n_ubatch)
                    :                 balloc.split_equal(n_ubatch, true, 0);

        if (ubatch.n_tokens == 0) {
            break;
        }

        ubatches.push_back(std::move(ubatch)); // NOLINT
    }

    // tokens are left over when the batch cannot be split
    if (balloc.get_n_used() >= balloc.get_n_tokens()) {
        auto sinfos = prepare(ubatches);

        if (!sinfos.empty()) {
            return std::make_unique<llama_kv_cache_context>(this, std::move(sinfos), std::move(ubatches));
        }
    }

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    return std::make_unique<llama_kv_cache_context>(this, lctx, get_has_shift(), std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    slot_info_vec_t res;

    // what each ubatch overwrote, to put back at the end
    struct undo_t {
        std::vector<uint32_t>       heads;
        std::vector<llama_kv_cells> cells;
    };
    std::vector<undo_t> undo;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        auto sinfo = find_slot(ubatch, false);
        if (sinfo.empty()) {
            success = false;
            break;
        }

        undo.push_back({ v_heads, {} });
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            undo.back().cells.push_back(v_cells[sinfo.strm[s]].cp(sinfo.idxs[s]));
        }

        // the next ubatch has to see this one in place
        apply_ubatch(sinfo, ubatch);

        res.push_back(std::move(sinfo));
    }

    GGML_ASSERT(!res.empty() || !success);

    for (size_t i = res.size(); i-- > 0; ) {
        const auto & sinfo = res[i];

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            v_cells[sinfo.strm[s]].set(sinfo.idxs[s], undo[i].cells[s]);

            // the saved heads are read by s and not by stream: kept as the original restores them
            v_heads[sinfo.strm[s]] = undo[i].heads[s];
        }
    }

    if (!success) {
        res.clear();
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    if (other) {
        return true;
    }

    bool updated = false;

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        for (size_t i = 0; i < sc_info.ssrc.size(); ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);
            assert(ssrc != sdst);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            for (const auto & layer : layers) {
                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (!do_shift) {
        return updated;
    }

    if (!get_can_shift()) {
        GGML_ABORT("The current KV cache / model configuration does not support K-shift");
    }

    LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

    const bool has_rope = hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
        std::any_of(layers.begin(), layers.end(), [&](const kv_layer & layer) {
            return hparams.has_rope(layer.il);
        });

    if (has_rope) {
        auto * sched = lctx->get_sched();

        ggml_backend_sched_reset(sched);

        auto * res = lctx->get_gf_res_reserve();

        res->reset();

        auto * gf = build_graph_shift(res, lctx);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
            return updated;
        }

        res->set_inputs(nullptr);

        if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
            return updated;
        }

        updated = true;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset_shift();
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {
    if (debug > 0) {
        const bool dump = debug > 2 || (debug == 2 && n_swa > 0);

        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto strm = seq_to_stream[ubatch.seq_id_unq[s]];
            const auto & cells = v_cells[strm];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, strm, cells.used_max_p1(), cells.get_used(), v_heads[strm], get_size(), n_swa);

            if (dump) {
                // the sequence of each cell ('.' empty, 'M' several), then the position of each cell
                std::string map_seq;
                std::string map_pos;

                for (uint32_t i = 0; i < cells.size(); ++i) {
                    const bool is_empty = cells.is_empty(i);

                    map_seq += is_empty                 ? "."
                             : cells.seq_count(i) == 1 ? std::to_string(cells.seq_get(i))
                             :                           "M";

                    std::string pos = is_empty ? "." : std::to_string(cells.pos_get(i));
                    pos.resize(std::max<size_t>(pos.size(), 5), ' ');
                    map_pos += pos;

                    if (i%256 == 255) {
                        map_seq += " *\n";
                        map_pos += " *";
                    }
                    if (i%64 == 63) {
                        map_pos += '\n';
                    }
                }

                LLAMA_LOG_DEBUG("\n%s\n", map_seq.c_str());
                LLAMA_LOG_DEBUG("\n%s\n", map_pos.c_str());
            }

            for (int seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
                if (cells.seq_pos_min(seq) >= 0) {
                    LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, strm,
                            seq, cells.seq_pos_min(seq), seq, cells.seq_pos_max(seq));
                }
            }
        }
    }

    // with several streams the ubatch holds the same number of tokens for each of its sequences
    const uint32_t n_seqs = n_stream > 1 ? ubatch.n_seqs_unq : 1;

    GGML_ASSERT(ubatch.n_tokens % n_seqs == 0);

    const uint32_t n_tokens = ubatch.n_tokens/n_seqs;

    slot_info res;

    res.s0 = LLAMA_MAX_SEQ;
    res.s1 = 0;
    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        const uint32_t strm = seq_to_stream[seq_id];

        res.s0 = std::min(res.s0, strm);
        res.s1 = std::max(res.s1, strm);

        res.strm[s] = strm;

        auto & idxs = res.idxs[s];
        idxs.reserve(n_tokens);

        const auto & cells = v_cells[strm];

        const uint32_t n_cells = cells.size();

        if (n_tokens > n_cells) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, n_cells);
            return { };
        }

        // a cell is free, or holds a single sequence whose window has moved past it (SWA)
        const auto can_use = [&](uint32_t i) {
            if (cells.is_empty(i)) {
                return true;
            }

            return swa_type != LLAMA_SWA_TYPE_NONE && cells.seq_count(i) == 1 &&
                llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(cells.seq_get(i)) + 1);
        };

        uint32_t head = v_heads[strm];

        // with enough room before the head, search from the start to fill the cache up
        if (head > cells.get_used() + 2*n_tokens) {
            head = 0;
        }

        // cells are tested in windows: all the tokens for a continuous slot, else one at a time
        const uint32_t n_test = cont ? n_tokens : 1;

        for (uint32_t n_tested = 0; idxs.size() < n_tokens; ) {
            if (cont) {
                idxs.clear();
            }

            if (n_tested >= n_cells) {
                return { };
            }

            if (head + n_test > n_cells) {
                n_tested += n_cells - head;
                head = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; ++i) {
                ++n_tested;

                if (can_use(head++)) {
                    idxs.push_back(head - 1);
                } else if (cont) {
                    break;
                }
            }
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    if (other) {
        return;
    }

    // highest position of each sequence in the cells this ubatch takes over (only a SWA cache reuses cells)
    llama_pos pos_max_rm[LLAMA_MAX_SEQ];
    std::fill_n(pos_max_rm, LLAMA_MAX_SEQ, -1);

    const size_t n_tps = sinfo.size();

    assert(ubatch.n_tokens == sinfo.n_stream()*n_tps);

    const bool is_2d   = ubatch.is_pos_2d();
    const bool has_ext = is_2d || ubatch.token || hparams.ple_n_heads > 0;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & cells = v_cells[sinfo.strm[s]];

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i   = s*n_tps + ii;
            const uint32_t idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                auto & pos_max = pos_max_rm[cells.seq_get(idx)];
                pos_max = std::max(pos_max, cells.pos_get(idx));

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (has_ext) {
                llama_kv_cell_ext ext;

                if (is_2d) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                if (ubatch.token && !(ubatch.is_mixed() && ubatch.type[i])) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // an embedding has no token id, the PLE layers get this one for it
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                cells.seq_add(idx, ubatch.seq_id[i][k]);
            }
        }
    }

    // A sequence has to keep every position of [pos_min, pos_max] in the cache, so the positions up to an overwritten one go too.
    // ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
        if (pos_max_rm[seq] == -1) {
            continue;
        }

        GGML_ASSERT(seq < seq_to_stream.size());

        const llama_pos pos_min = v_cells[seq_to_stream[seq]].seq_pos_min(seq);

        if (pos_min <= pos_max_rm[seq]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, pos_min, pos_max_rm[seq], seq);

            seq_rm(seq, pos_min, pos_max_rm[seq] + 1);
        }
    }

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        v_heads[sinfo.strm[s]] = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // a K-shift rotates with one n_rot for all layers (Step35 has one per layer) and one position per embedding
    return model.arch != LLM_ARCH_STEP35 && hparams.n_pos_per_embd() == 1;
}

uint32_t llama_kv_cache::get_size() const {
    return v_cells[seq_to_stream[0]].size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    return std::any_of(v_cells.begin(), v_cells.begin() + n_stream, [](const llama_kv_cells & cells) {
        return cells.get_has_shift();
    });
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    return layers[map_layer_ids.at(il)].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    return v_cells[get_stream(seq_id)];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t res = 0;

    for (const auto strm : sinfo.strm) {
        const auto & cells = v_cells[strm];

        res = std::max(res, std::min(cells.size(), std::max(N_KV_PAD, GGML_PAD(cells.used_max_p1(), N_KV_PAD))));
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    const uint32_t n_seqs = ubatch.n_seqs_unq;

    if (n_seqs == 1) {
        return 1;
    }

    // an equal split with single-sequence sets
    if (ubatch.equal_seqs() && ubatch.n_seqs == n_seqs) {
        return n_seqs;
    }

    // n_seqs runs of the same length with one sequence each, which are then all different
    // f.ex. one token per sequence, or the drafts of several slots
    if (ubatch.n_tokens % n_seqs == 0) {
        const uint32_t n_tps = ubatch.n_tokens/n_seqs;

        uint32_t i = 0;
        while (i < ubatch.n_tokens && ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0]) {
            ++i;
        }

        if (i == ubatch.n_tokens) {
            return n_seqs;
        }
    }

    // TODO: slices with coupled sequences
    return 1;
}

// the sequences and the lowest unmasked position of each slice of the ubatch
static std::vector<llama_kv_rows_slice> kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    const uint32_t  n_tps = ubatch.n_tokens/n_slices;
    const llama_pos n     = n_swa;

    // only these windows mask more cells as the position grows
    const bool has_p_min = n_swa > 0 && (swa_type == LLAMA_SWA_TYPE_STANDARD || swa_type == LLAMA_SWA_TYPE_CHUNKED);

    for (uint32_t s = 0; s < n_slices; ++s) {
        const llama_pos * pos = ubatch.pos + s*n_tps;

        if (n_slices == 1) {
            res[s].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
        } else {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }

        if (has_p_min) {
            const llama_pos p = *std::min_element(pos, pos + n_tps);

            res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - n + 1 : (p/n)*n;
        }
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const auto & cells = v_cells[0];

    uint32_t n_max = 0;

    for (const auto & slice : kv_rows_slices(ubatch, get_n_kv_slices(ubatch), n_swa, swa_type)) {
        // an upper bound: a cell shared by sequences of the slice counts once for each
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slice.seq_ids) {
            n += cells.seq_n_cells(seq_id, slice.p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // never 0, which stands for no kv_rows
    return std::min(std::max(N_KV_PAD, GGML_PAD(n_max, N_KV_PAD)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    auto * k = layers[map_layer_ids.at(il)].k;

    assert(k->ne[0] == hparams.n_embd_k_gqa(il));

    const size_t nb_stream = ggml_row_size(k->type, k->ne[0]*get_size());

    // [n_embd_head, n_head, n_kv, n_stream]
    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, sinfo.s1 - sinfo.s0 + 1,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, k->ne[0]),
            nb_stream,
            nb_stream*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    auto * v = layers[map_layer_ids.at(il)].v;

    // [TAG_V_CACHE_VARIABLE]
    assert(v->ne[0] >= hparams.n_embd_v_gqa(il));

    const uint64_t kv_size     = get_size();
    const uint32_t n_embd_head = hparams.n_embd_head_v(il);
    const uint32_t n_head      = hparams.n_head_kv(il);
    const uint32_t ns          = sinfo.s1 - sinfo.s0 + 1;

    const size_t nb_stream = ggml_row_size(v->type, v->ne[0]*kv_size);

    if (!v_trans) {
        return ggml_view_4d(ctx, v,
                n_embd_head, n_head, n_kv, ns,
                ggml_row_size(v->type, n_embd_head),
                ggml_row_size(v->type, v->ne[0]),
                nb_stream,
                nb_stream*sinfo.s0);
    }

    // transposed: [n_kv, n_head, n_embd_head, n_stream]
    return ggml_view_4d(ctx, v,
            n_kv, n_head, n_embd_head, ns,
            ggml_row_size(v->type, kv_size*n_embd_head),
            ggml_row_size(v->type, kv_size),
            nb_stream,
            nb_stream*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    return ggml_needs_scale(type_k()) ? layers[map_layer_ids.at(il)].k_scale : nullptr;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    return ggml_needs_scale(type_v()) ? layers[map_layer_ids.at(il)].v_scale : nullptr;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    auto * k = layers[map_layer_ids.at(il)].k;

    const int64_t n_embd_gqa = k_cur->ne[0]*k_cur->ne[1];
    const int64_t n_tokens   = k_cur->ne[2];

    // the heads are contiguous, so the first two dims merge
    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    // the indices address the cells of all streams
    if (k->ne[2] > 1) {
        assert(n_embd_gqa == k->ne[0]);

        k = ggml_reshape_2d(ctx, k, n_embd_gqa, k->ne[1]*k->ne[2]);
    }

    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    auto * v = layers[map_layer_ids.at(il)].v;

    const int64_t n_embd_gqa = v_cur->ne[0]*v_cur->ne[1];
    const int64_t n_tokens   = v_cur->ne[2];

    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);

    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (v->ne[2] > 1) {
            assert(n_embd_gqa == v->ne[0]);

            v = ggml_reshape_2d(ctx, v, n_embd_gqa, v->ne[1]*v->ne[2]);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    // a copy is needed unless the tokens are contiguous as well
    v_cur = ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]
        ? ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens)
        : ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // transposed: every element is a row of its own, see set_input_v_idxs()
    v     = ggml_reshape_2d(ctx, v,     1, ggml_nelements(v));
    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v, v_cur, v_idxs);
}

static ggml_tensor * build_input_idxs(ggml_context * ctx, int64_t n, const char * name) {
    ggml_tensor * res = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);

    ggml_set_input(res);
    ggml_set_name(res, name);

    return res;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return build_input_idxs(ctx, ubatch.n_tokens, "attn_inp_k_idxs");
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return build_input_idxs(ctx, v_trans ? ubatch.n_tokens*hparams.n_embd_v_gqa_max() : ubatch.n_tokens, "attn_inp_v_idxs");
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);

    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }

    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);

    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }

    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    GGML_ASSERT(ubatch->n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = (int64_t) sinfo.strm[s]*get_size();

        for (const uint32_t idx : sinfo.idxs[s]) {
            *data++ = offs + idx;
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    if (!v_trans) {
        set_input_k_idxs(dst, ubatch, sinfo);
        return;
    }

    GGML_ASSERT(ubatch->n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int64_t * data = (int64_t *) dst->data;

    // element j of cell idx is at j*kv_size + idx of its stream
    const int64_t kv_size      = get_size();
    const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

        for (const uint32_t idx : sinfo.idxs[s]) {
            for (int64_t j = 0; j < n_embd_v_gqa; ++j) {
                *data++ = offs + j*kv_size + idx;
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            *data++ = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

namespace {

struct attn_mask_args {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream; // of the ubatch
    int64_t n_tps;    // tokens per stream

    // [n_kv, n_stream] cell of each mask column, negative for padding; nullptr: column c is cell c
    const int32_t * rows;

    // all tokens of a sequence get the mask row of its first token (dspark draft blocks)
    bool block_uniform;
};

enum attn_mask_flags {
    MASK_CAUSAL = 1,
    MASK_SWA    = 2,
    MASK_2D     = 4,
    MASK_ALIBI  = 8,
    MASK_N      = 16,
};

// data: [n_kv, n_tokens]. The flags are compile-time so that the per-cell test stays branch-free where it can.
template <typename T, unsigned flags>
void attn_mask_fill(const attn_mask_args & args, T * data) {
    const auto * ubatch = args.ubatch;

    const uint32_t n_kv = args.n_kv;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // per sequence: lowest position and first token in the ubatch
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    uint32_t  seq_first  [LLAMA_MAX_SEQ];

    std::fill_n(seq_pos_min, LLAMA_MAX_SEQ, INT32_MAX);
    std::fill_n(seq_first,   LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first  [seq_id] = std::min(seq_first  [seq_id], i);
    }

    // The rows of the tokens of one sequence differ only near the positions of the ubatch (causal mask, SWA).
    // The first row of a sequence is computed in full and notes those columns; the others copy it and redo them.
    // Not possible with ALiBi, where every value depends on the distance.
    // ref: https://github.com/ggml-org/llama.cpp/pull/18842
    struct seq_row {
        uint32_t src;
        std::vector<uint32_t> cols;
    };

    for (uint32_t s = 0; s < args.n_stream; ++s) {
        std::unordered_map<llama_seq_id, seq_row> seq_rows;

        const int32_t * rows = args.rows ? args.rows + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < args.n_tps; ++ii) {
            const uint32_t i = s*args.n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = args.v_cells.at(args.seq_to_stream[seq_id]);

            // the token whose position the row is made for
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

            const llama_pos p1   = ubatch->pos[iq];
            const llama_pos p1_x = flags & MASK_2D ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = flags & MASK_2D ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            T * row = data + (uint64_t) n_kv*i;

            // sets column c; a column that later tokens of the sequence have to redo is added to note
            const auto set_col = [&](uint32_t c, std::vector<uint32_t> * note) {
                const int32_t j = rows ? rows[c] : (int32_t) c;

                row[c] = mask_drop;

                if (j < 0 || cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
                    return;
                }

                const llama_pos p0 = cells.pos_get(j);

                if (note && p0 + (int32_t) (args.n_swa + 32) >= seq_pos_min[seq_id]) {
                    note->push_back(c);
                }

                if (flags & MASK_CAUSAL) {
                    // future tokens, with M-RoPE also those later in the image
                    if (p0 > p1 || ((flags & MASK_2D) && p0 == p1 && cells.ext_get(j).is_2d_gt(p1_x, p1_y))) {
                        return;
                    }
                }

                if (flags & MASK_SWA) {
                    // see llama_non_causal_type
                    const bool in_span = !(flags & MASK_CAUSAL) &&
                        args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];

                    if (!in_span && llama_hparams::is_masked_swa(args.n_swa, args.swa_type, p0, p1)) {
                        return;
                    }
                }

                row[c] = flags & MASK_ALIBI ? llama_cast<T>(static_cast<float>(-std::abs(p0 - p1))) : mask_keep;
            };

            if (flags & MASK_ALIBI) {
                for (uint32_t c = 0; c < n_kv; ++c) {
                    set_col(c, nullptr);
                }
                continue;
            }

            const auto [it, is_first] = seq_rows.try_emplace(seq_id);

            auto & first = it->second;

            if (is_first) {
                first.src = i;
                first.cols.reserve(ubatch->n_tokens + args.n_swa + 32);

                for (uint32_t c = 0; c < n_kv; ++c) {
                    set_col(c, &first.cols);
                }
            } else {
                const T * src = data + (uint64_t) n_kv*first.src;

                std::copy(src, src + n_kv, row);

                for (const uint32_t c : first.cols) {
                    set_col(c, nullptr);
                }
            }
        }
    }
}

template <typename T, size_t... F>
void attn_mask_dispatch(const attn_mask_args & args, T * data, unsigned flags, std::index_sequence<F...>) {
    static constexpr void (*impl[])(const attn_mask_args &, T *) = { attn_mask_fill<T, F>... };

    impl[flags](args, data);
}

} // namespace

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    const bool has_rows = attn_mask.rows && attn_mask.rows->buffer;

    if (has_rows) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        // [n_rows, n_slices]
        v_cells[0].get_seq_cells(kv_rows_slices(*ubatch, attn_mask.rows->ne[1], n_swa, swa_type),
                (int32_t *) attn_mask.rows->data, attn_mask.rows->ne[0]);
    }

    // a graph that only stores K/V leaves the mask unallocated
    if (!attn_mask.raw || !attn_mask.raw->buffer) {
        return;
    }

    ggml_tensor * dst = attn_mask.raw;

    const int64_t n_kv = dst->ne[0];
    const int64_t ns   = dst->ne[3];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (has_rows) {
        GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == ns);
    }

    GGML_ASSERT(ubatch->n_tokens%ns == 0);

    // see llama_non_causal_type: only the SWA or only the dense caches (layers) become non-causal
    const bool is_swa = swa_type != LLAMA_SWA_TYPE_NONE;

    if (!causal_attn) {
        causal_attn = (hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY   && !is_swa) ||
                      (hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY &&  is_swa);
    }

    const attn_mask_args args = {
        hparams, ubatch, v_cells, seq_to_stream, n_swa, swa_type,
        n_kv, ns, ubatch->n_tokens/ns,
        has_rows ? (const int32_t *) attn_mask.rows->data : nullptr,
        attn_mask.block_uniform,
    };

    const unsigned flags =
        (causal_attn         ? MASK_CAUSAL : 0) |
        (is_swa              ? MASK_SWA    : 0) |
        (ubatch->is_pos_2d() ? MASK_2D     : 0) |
        (hparams.use_alibi   ? MASK_ALIBI  : 0);

    const auto all_flags = std::make_index_sequence<MASK_N>();

    if (dst->type == GGML_TYPE_F16) {
        attn_mask_dispatch(args, (ggml_fp16_t *) dst->data, flags, all_flags);
    } else {
        attn_mask_dispatch(args, (float *) dst->data, flags, all_flags);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto & cells = v_cells[0];

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        for (int32_t j = 0; j < n_kv; ++j) {
            // an empty cell is masked in the attention, so its bucket does not matter
            const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

            *data++ = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();

    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    struct seq_data {
        std::vector<int32_t> order; // its cells below n_kv by position, then cell (image tokens share a position)
        std::vector<int32_t> rank;  // cell -> index in order, -1 for the cells of others
        std::vector<int32_t> pools; // pool of each complete group of kpool cells of order
    };
    std::vector<seq_data> seqs(ubatch->n_seqs_unq);

    std::vector<int32_t> members; // [kpool, n_pool]
    std::vector<int32_t> first;   // first member of each pool

    // sequences with a common prefix have its pools in common
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        auto & seq = seqs[s];

        seq.rank.assign(n_kv, -1);

        for (const auto & [p, cell] : cells.seq_pos_get(ubatch->seq_id_unq[s])) {
            if (cell < n_kv) {
                seq.rank[cell] = seq.order.size();
                seq.order.push_back(cell);
            }
        }

        for (size_t g = 0; (g + 1)*kpool <= seq.order.size(); ++g) {
            const auto beg = seq.order.begin() + g*kpool;
            const auto end = beg + kpool;

            int32_t k = first.size();
            if (dedup) {
                k = pool_of.try_emplace(std::vector<int32_t>(beg, end), k).first->second;
            }
            if (k == (int32_t) first.size()) {
                members.insert(members.end(), beg, end);
                first.push_back(*beg);
            }

            seq.pools.push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is masked, but its members are still gathered: cell 0
    members.resize(kpool*n_pool, 0);

    // M-RoPE planes: t, y, x, t
    std::vector<int32_t> pos(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        pos[k] = cells.pos_get(first[k]);

        if (n_planes == 4) {
            const auto & ext = cells.ext_get(first[k]);

            pos[1*n_pool + k] = ext.y;
            pos[2*n_pool + k] = ext.x;
            pos[3*n_pool + k] = pos[k];
        }
    }

    std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token of several sequences has the same history in all of them
        const auto & seq = seqs[ubatch->seq_idx[ubatch->seq_id[i][0]]];

        const int32_t cell = sinfo.idxs[0][i];
        const int32_t r    = seq.rank[cell];
        GGML_ASSERT(r >= 0);

        const int32_t group = r/kpool;

        for (int32_t g = 0; g < group; ++g) {
            mask[i*n_pool + seq.pools[g]] = zero;
        }

        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;

            tail[i*kpool + m] = rm <= r ? seq.order[rm] : cell;
        }
    }

    ggml_backend_tensor_set(pool_idxs, members.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pos.data(),     0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, mask.data(),    0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail.data(),    0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // the 2D position of M-RoPE, the token id of the PLE / Engram n-gram hashes
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);

    const int64_t n_kv = dst->ne[0];

    std::vector<int32_t> data;
    data.reserve(n_kv*ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));

        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t dist = cells.is_empty(j) ? -1 : (int64_t) ubatch->pos[i] - cells.pos_get(j);

            data.push_back(dist >= 0 && dist < extent ? dist : extent);
        }
    }

    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.assign(n_tokens*n, LLAMA_TOKEN_NULL);

    // Positions do not order the tokens of an embedding ubatch (an image can have one position for all of them) nor
    // of a mixed one: there the predecessors are found by the order in the ubatch.
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord(by_order ? n_tokens : 0); // index of a token among the tokens of its sequence
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_tokens;

    for (uint32_t i = 0; i < ord.size(); ++i) {
        auto & tokens = seq_tokens[ubatch.seq_id[i][0]];

        ord[i] = tokens.size();
        tokens.push_back(i);
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: the history of a token of several sequences is ambiguous, the n-gram architectures have to reject it
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        const auto & cells = get_cells(seq_id);

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = n - j;

            llama_pos p = ubatch.pos[i] - d;

            if (by_order) {
                const auto & tokens = seq_tokens[seq_id];

                // an earlier token of the ubatch, else d - ord[i] positions before its first one
                const int64_t k = (int64_t) ord[i] - d;

                p = k >= 0 ? ubatch.pos[tokens[k]] : ubatch.pos[tokens[0]] + (llama_pos) k;
            }

            // the cells already hold the ubatch itself; the nearest cell at or before p also covers M-RoPE gaps
            if (p >= 0) {
                res[i*n + j] = cells.seq_pos_tok_le(seq_id, p);
            }
        }
    }
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    // @ngxson: a K-shift rotates the whole vector, for which M-RoPE is a plain RoPE in NeoX order
    // ref: https://github.com/ggml-org/llama.cpp/pull/13870
    const int rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE ? LLAMA_ROPE_TYPE_NEOX : rp.type;

    const int64_t n_head      = hparams.n_head_kv(il);
    const int64_t n_embd_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head = hparams.n_embd_head_k(il);
    const int64_t n_cells     = ggml_nelements(k)/n_embd_gqa;

    const auto rope = [&](ggml_tensor * cur, bool inplace) {
        return (inplace ? ggml_rope_ext_inplace : ggml_rope_ext)(ctx, cur,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    };

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // in place, on the rotated dims only
        return rope(ggml_view_3d(ctx, k,
                    rp.n_rot, n_head, n_cells,
                    ggml_row_size(k->type, n_embd_head),
                    ggml_row_size(k->type, n_embd_gqa),
                    ggml_row_size(k->type, rp.n_offs)), true);
    }

    // through F32, on whole rows since a head need not be a multiple of the block size
    ggml_tensor * cur = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head, n_head, n_cells);

    // the Hadamard rotation is taken off and put back (it is its own inverse)
    if (rot) {
        cur = llama_mul_mat_hadamard(ctx, cur, rot);
    }

    // RoPE commutes with the RMS norm, but not with its weight
    if (rp.k_norm) {
        cur = ggml_div(ctx, cur, rp.k_norm);
    }

    cur = rope(cur, false);
    if (rp.n_offs > 0) {
        cur = ggml_rope_set_offset(cur, rp.n_offs);
    }

    if (rp.k_norm) {
        cur = ggml_mul(ctx, cur, rp.k_norm);
    }

    if (rot) {
        cur = llama_mul_mat_hadamard(ctx, cur, rot);
    }

    return ggml_cpy(ctx, cur, k);
}

namespace {

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);

        if (k_shift && k_shift->buffer) {
            kv_self->set_input_k_shift(k_shift);
        }
    }

    ggml_tensor * k_shift = nullptr; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

} // namespace

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        if (hparams.has_rope(layer.il)) {
            ggml_build_forward_expand(gf, build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, layer.il));
        }
    }

    res->add_input(std::move(inp));

    return gf;
}

//
// state
//
// u32 n_stream, then per stream: u32 cell_count and, unless 0, the meta data of the cells and their tensor data

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    write_pod(io, n_stream);

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        // the cells of the sequence that its window still covers, or all used cells for -1
        cell_ranges_t ranges;

        uint32_t cell_count = 0;

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                continue;
            }

            if (seq_id != -1 && (!cells.seq_has(i, seq_id) ||
                        llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id)))) {
                continue;
            }

            if (!ranges.empty() && ranges.back().second == i) {
                ranges.back().second++;
            } else {
                ranges.emplace_back(i, i + 1);
            }

            ++cell_count;
        }

        write_pod(io, cell_count);

        if (cell_count > 0) {
            state_write_meta(io, s, ranges, seq_id);
            state_write_data(io, s, ranges);
        }
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
        slot_info_vec_t * sinfos_out,
  const slot_info_vec_t * sinfos_in) {
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: [TAG_LLAMA_SEQ_ID_NEG] negative ids other than -1
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    if (read_pod<uint32_t>(io) != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // once for all streams: clear() empties every one of them
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto cell_count = read_pod<uint32_t>(io);

        const slot_info * sinfo_in = sinfos_in ? &(*sinfos_in)[s] : nullptr;

        if (cell_count == 0) {
            // the two caches have to agree cell for cell
            if (sinfo_in && !sinfo_in->empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool ok = state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfo_in);

        try {
            ok = ok && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            ok = false;
        }

        if (!ok) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

template <typename H, typename D>
bool llama_kv_cache::visit_cell_data(uint32_t strm, const cell_ranges_t & ranges, H && header, D && data) const {
    const size_t kv_size = v_cells[strm].size();

    for (const bool is_k : { true, false }) {
        for (const auto & layer : layers) {
            auto * t = is_k ? layer.k_stream[strm] : layer.v_stream[strm];
            if (!t) {
                continue;
            }

            const uint32_t n_embd = is_k ? hparams.n_embd_k_gqa(layer.il) : hparams.n_embd_v_gqa(layer.il);

            if (!header(t, is_k, layer.il, n_embd)) {
                return false;
            }

            // a transposed V has one element of every cell in each of its n_embd rows
            const bool   is_trans = !is_k && v_trans;
            const size_t size     = is_trans ? ggml_type_size(t->type) : ggml_row_size(t->type, n_embd);

            for (uint32_t j = 0; j < (is_trans ? n_embd : 1); ++j) {
                for (const auto & [from, to] : ranges) {
                    data(t, (from + j*kv_size)*size, (to - from)*size);
                }
            }
        }
    }

    return true;
}

// per cell: i32 pos, u32 n_seq_id, the llama_kv_cell_ext if has_cell_ext(), n_seq_id i32 sequence ids
void llama_kv_cache::state_write_meta(llama_io_write_i & io, uint32_t strm, const cell_ranges_t & ranges, llama_seq_id seq_id) const {
    const auto & cells = v_cells[strm];

    for (const auto & [from, to] : ranges) {
        for (uint32_t i = from; i < to; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if ((seq_id == -1 || seq_id == cur) && cells.seq_has(i, cur)) {
                    seq_ids.push_back(cur);
                }
            }

            write_pod(io, cells.pos_get(i));
            write_pod(io, (uint32_t) seq_ids.size());

            if (has_cell_ext()) {
                write_pod(io, cells.ext_get(i));
            }

            for (const llama_seq_id id : seq_ids) {
                write_pod(io, id);
            }
        }
    }
}

// u32 v_trans, n_layer, n_rot_k, n_rot_v, then per tensor (see visit_cell_data()) i32 type and
//   u64 row size, the rows of the cells; or for a transposed V
//   u32 element size, u32 n_embd_v_gqa, the elements of the cells row by row
void llama_kv_cache::state_write_data(llama_io_write_i & io, uint32_t strm, const cell_ranges_t & ranges) const {
    write_pod(io, (uint32_t) v_trans);
    write_pod(io, (uint32_t) layers.size());
    write_pod(io, n_rot_k);
    write_pod(io, n_rot_v);

    visit_cell_data(strm, ranges,
        [&](ggml_tensor * t, bool is_k, uint32_t, uint32_t n_embd) {
            write_pod(io, (int32_t) t->type);

            if (is_k || !v_trans) {
                write_pod(io, (uint64_t) ggml_row_size(t->type, n_embd));
            } else {
                write_pod(io, (uint32_t) ggml_type_size(t->type));
                write_pod(io, n_embd);
            }

            return true;
        },
        [&](ggml_tensor * t, size_t offset, size_t size) {
            io.write_tensor(t, offset, size);
        });
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
        return false;
    }

    // a mirrored cache has to restore as many cells as the one it mirrors
    const auto check_sinfo_in = [&]() {
        if (!sinfo_in) {
            return true;
        }

        const int n_cells_in = sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size();

        if (sinfo_in->n_stream() == 1 && n_cells_in == (int) cell_count && !sinfo_in->empty()) {
            return true;
        }

        LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", "state_read_meta", n_cells_in, cell_count);
        return false;
    };

    const bool has_ext = has_cell_ext();

    if (dest_seq_id == -1) {
        // the whole cache: the cells go to 0, 1, ..., which is where a mirrored cache has them as well
        if (!check_sinfo_in()) {
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            const auto pos      = read_pod<llama_pos>(io);
            const auto n_seq_id = read_pod<uint32_t>(io);

            cells.pos_set(i, pos);

            if (has_ext) {
                cells.ext_set(i, read_pod<llama_kv_cell_ext>(io));
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                const auto seq_id = read_pod<llama_seq_id>(io);

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        v_heads[strm] = 0;

        return true;
    }

    // a single sequence: its cells are stored like a ubatch of dest_seq_id

    seq_rm(dest_seq_id, -1, -1);

    llama_batch_allocr balloc(hparams.n_pos_per_embd());

    llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

    ubatch.seq_id_unq[0] = dest_seq_id;

    std::vector<llama_kv_cell_ext> exts(has_ext ? cell_count : 0);

    for (uint32_t i = 0; i < cell_count; ++i) {
        const auto pos      = read_pod<llama_pos>(io);
        const auto n_seq_id = read_pod<uint32_t>(io);

        if (n_seq_id != 1) {
            LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
            return false;
        }

        if (has_ext) {
            const auto ext = exts[i] = read_pod<llama_kv_cell_ext>(io);

            if (hparams.n_pos_per_embd() > 1) {
                ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
            }

            ubatch.token[i] = ext.tok;
        }

        // the saved sequence id is replaced by dest_seq_id
        read_pod<llama_seq_id>(io);

        ubatch.pos[i]      = pos;
        ubatch.n_seq_id[i] = n_seq_id;
        ubatch.seq_id[i]   = &dest_seq_id;
    }

    if (sinfo_in) {
        if (!check_sinfo_in()) {
            return false;
        }

        // cell indices mean the same in both caches as long as their streams line up
        sinfo = *sinfo_in;
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.strm[0] = strm;

        // The seq_rm() above freed the cells the sequence had. Any other cell in the way means that the caches
        // had drifted apart before, which must not go unnoticed.
        for (const uint32_t idx : sinfo.idxs[0]) {
            if (idx >= cells.size() || !cells.is_empty(idx)) {
                LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                return false;
            }
        }
    } else {
        sinfo = find_slot(ubatch, false);
        if (sinfo.empty()) {
            LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__, cell_count);
            return false;
        }
    }

    apply_ubatch(sinfo, ubatch);

    // apply_ubatch() builds the ext from the ubatch, which has this cache's n_pos_per_embd: a cache without M-RoPE
    // that mirrors one with it (the qwen4exp QSA indexer) would lose x and y. The saved ext goes back as it was.
    // see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
    for (uint32_t i = 0; i < exts.size(); ++i) {
        cells.ext_set(sinfo.idxs[0][i], exts[i]);
    }

    LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

    GGML_ASSERT(sinfo.n_stream() == 1);
    GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
    for (uint32_t i = 0; i < cell_count; ++i) {
        const uint32_t idx = sinfo.idxs[0][i];
        GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
        GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    const char * func = __func__;

    const uint32_t n_cells = v_cells[strm].size();

    const auto v_trans_ref = read_pod<uint32_t>(io);
    const auto n_layer_ref = read_pod<uint32_t>(io);
    const auto n_rot_k_ref = read_pod<uint32_t>(io);
    const auto n_rot_v_ref = read_pod<uint32_t>(io);

    if (n_layer_ref != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", func, n_layer_ref, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > n_cells) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", func, cell_count, n_cells);
        return false;
    }

    if (v_trans != (bool) v_trans_ref) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", func);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", func, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", func, n_rot_v_ref, n_rot_v);
        return false;
    }

    return visit_cell_data(strm, cell_runs(sinfo.idxs[0]),
        [&](ggml_tensor * t, bool is_k, uint32_t il, uint32_t n_embd) {
            const char * kv = is_k ? "key" : "value";

            const int32_t type     = t->type;
            const auto    type_ref = read_pod<int32_t>(io);
            if (type != type_ref) {
                LLAMA_LOG_ERROR("%s: mismatched %s type (%d != %d, layer %d)\n", func, kv, type, type_ref, il);
                return false;
            }

            if (is_k || !v_trans) {
                const size_t size_row     = ggml_row_size(t->type, n_embd);
                const size_t size_row_ref = read_pod<uint64_t>(io);
                if (size_row != size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched %s row size (%zu != %zu, layer %d)\n", func, kv, size_row, size_row_ref, il);
                    return false;
                }

                return true;
            }

            const size_t size_el     = ggml_type_size(t->type);
            const size_t size_el_ref = read_pod<uint32_t>(io);
            if (size_el != size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", func, size_el, size_el_ref, il);
                return false;
            }

            const auto n_embd_ref = read_pod<uint32_t>(io);
            if (n_embd != n_embd_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", func, n_embd, n_embd_ref, il);
                return false;
            }

            return true;
        },
        [&](ggml_tensor * t, size_t offset, size_t size) {
            io.read_tensor(t, offset, size);
        });
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    const uint32_t strm = get_stream(seq_id);

    const auto & cells = v_cells[strm];

    slot_info sinfo;

    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // the data of a cell that another sequence uses as well stays
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (sinfo.empty()) {
        return;
    }

    // the attention can still read the data of free cells
    visit_cell_data(strm, cell_runs(sinfo.idxs[0]),
        [](ggml_tensor *, bool, uint32_t, uint32_t) {
            return true;
        },
        [](ggml_tensor * t, size_t offset, size_t size) {
            ggml_backend_tensor_memset(t, 0, offset, size);
        });
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    const uint32_t n_stream = kv->get_n_stream();

    n_kv = kv->get_size();

    // the worst case for reserving the graph; only a unified cache has per-sequence cell lists
    n_kv_rows = n_stream == 1 ? n_kv : 0;

    // the graph only needs the shape of a slot: one cell in every stream
    llama_kv_cache::slot_info sinfo;

    sinfo.s0 = 0;
    sinfo.s1 = n_stream - 1;

    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfo.strm.push_back(s);
        sinfo.idxs.push_back({ 0 });
    }

    sinfos.push_back(std::move(sinfo));
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) :
    status(do_shift || !sc_info.empty() ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE),
    kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) :
    status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ++i_cur < ubatches.size();
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // without ubatches this is an update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);
        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);

    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}
