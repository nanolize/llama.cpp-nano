#include "llama-kv-cache-msa.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

llama_kv_cache_msa::llama_kv_cache_msa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
    const layer_filter_cb & filter,
    const layer_filter_cb & filter_idx,
    const  layer_reuse_cb & reuse) :
    hparams_idx(model.hparams),
    n_stream(unified ? 1 : n_seq_max),
    n_seq_max(n_seq_max),
    n_swa(n_swa),
    swa_type(swa_type) {
    // the indexer has one key head of its own size per layer and the RoPE parameters of the main cache
    hparams_idx.n_head_kv_arr.fill(1);
    hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size;

    const auto create = [&](const char * name, const llama_hparams & hparams, const layer_filter_cb & filter_kv) {
        LLAMA_LOG_INFO("llama_kv_cache_msa: creating %s KV cache, size = %u cells\n", name, kv_size);

        return std::make_unique<llama_kv_cache>(
                model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max,
                n_swa, swa_type, nullptr, filter_kv, reuse, nullptr);
    };

    a = create("main",    model.hparams, filter);
    b = create("indexer", hparams_idx,   filter_idx);
}

llama_memory_context_ptr llama_kv_cache_msa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool) {
    using ctx_t = llama_kv_cache_msa_context;

    if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                [&]() { return n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0); },
                a.get(), b.get())) {
        return ctx;
    }

    return std::make_unique<ctx_t>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

uint32_t llama_kv_cache_msa_context::get_n_pos() const {
    llama_pos pos_max = -1;
    for (uint32_t seq_id = 0; seq_id < kv->get_n_seq_max(); ++seq_id) {
        pos_max = std::max(pos_max, kv->seq_pos_max(seq_id));
    }

    // padded so that the graph stays the same across batches and can be reused
    return std::max(256u, GGML_PAD((uint32_t) (pos_max + 1), 256u));
}

// calls fn(stream, cells of its sequence) for each of the n_stream equal runs of tokens of the ubatch
template <typename F>
static void msa_for_each_stream(const llama_kv_cache * kv, const llama_ubatch & ubatch, int64_t n_stream, F fn) {
    GGML_ASSERT(ubatch.n_tokens % n_stream == 0);

    for (int64_t s = 0; s < n_stream; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id[s*(ubatch.n_tokens/n_stream)][0];

        fn(s, seq_id, kv->get_cells(seq_id));
    }
}

// calls fn(cell, pos) for the cells of seq_id whose position is in [0, n_pos)
template <typename F>
static void msa_for_each_pos(const llama_kv_cells & cells, llama_seq_id seq_id, int64_t n_pos, F fn) {
    for (uint32_t j = 0; j < cells.size(); ++j) {
        if (cells.is_empty(j) || !cells.seq_has(j, seq_id)) {
            continue;
        }

        const llama_pos pos = cells.pos_get(j);
        if (pos >= 0 && pos < n_pos) {
            fn(j, pos);
        }
    }
}

void llama_kv_cache_msa_context::set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t div) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(div > 0);

    const int64_t n_kv = dst->ne[0];

    msa_for_each_stream(kv->get_base(), *ubatch, dst->ne[1],
            [&](int64_t s, llama_seq_id seq_id, const llama_kv_cells & cells) {
        int32_t * data = (int32_t *) dst->data + s*n_kv;

        for (int64_t j = 0; j < n_kv; ++j) {
            data[j] = cells.is_empty((uint32_t) j) || !cells.seq_has((uint32_t) j, seq_id) ? 0 : cells.pos_get((uint32_t) j)/div;
        }
    });
}

void llama_kv_cache_msa_context::set_input_pos_slot(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I32 || dst->type == GGML_TYPE_F32);

    const int64_t n_pos = dst->ne[0];

    // both types have 4 bytes per element
    memset(dst->data, 0, n_pos*dst->ne[1]*sizeof(int32_t));

    msa_for_each_stream(kv->get_base(), *ubatch, dst->ne[1],
            [&](int64_t s, llama_seq_id seq_id, const llama_kv_cells & cells) {
        msa_for_each_pos(cells, seq_id, n_pos, [&](uint32_t j, llama_pos pos) {
            if (dst->type == GGML_TYPE_I32) {
                ((int32_t *) dst->data)[s*n_pos + pos] = j;
            } else {
                ((float *) dst->data)[s*n_pos + pos] = j;
            }
        });
    });
}

void llama_kv_cache_msa_context::set_input_pos_mask(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_pos    = dst->ne[0];

    GGML_ASSERT(dst->ne[1] == n_tokens);

    float * data = (float *) dst->data;

    std::fill(data, data + n_pos*n_tokens, -INFINITY);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id  = ubatch->seq_id[i][0];
        const llama_pos    pos_cur = ubatch->pos[i];

        msa_for_each_pos(kv->get_base()->get_cells(seq_id), seq_id, n_pos, [&](uint32_t, llama_pos pos) {
            // causal, inside the window if there is one
            if (pos <= pos_cur && !llama_hparams::is_masked_swa(kv->get_n_swa(), kv->get_swa_type(), pos, pos_cur)) {
                data[i*n_pos + pos] = 0.0f;
            }
        });
    }
}
