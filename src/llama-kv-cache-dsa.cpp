#include "llama-kv-cache-dsa.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <numeric>

llama_kv_cache_dsa::llama_kv_cache_dsa(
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
    const layer_filter_cb & filter_mla,
    const layer_filter_cb & filter_lid,
    const  layer_reuse_cb & reuse) :
    hparams_lid(model.hparams), n_stream(unified ? 1 : n_seq_max) {
    LLAMA_LOG_INFO("%s: creating main KV cache, size = %u cells\n", __func__, kv_size);

    a = std::make_unique<llama_kv_cache>(
            model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_mla, reuse, nullptr);

    // the indexer keys get a llama_kv_cache whose hparams describe one key head of the indexer size
    hparams_lid.n_head_kv_arr.fill(1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;

    // a pooled indexer caches the value and the gate of each token and builds the pooled key in the graph,
    // where it is rotated: the cached rows carry no position and a K-shift must leave them alone
    if (model.hparams.indexer_kpool > 0) {
        hparams_lid.n_embd_head_k_full *= 2;
        hparams_lid.rope_pattern.fill(0);
    }

    // KV sharing is for the MLA cache, every indexer layer owns its keys
    std::iota(hparams_lid.kv_source_impl.begin(), hparams_lid.kv_source_impl.end(), 0);

    LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

    b = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_lid, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_lid, nullptr, nullptr, "", true);
}

llama_memory_context_ptr llama_kv_cache_dsa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool) {
    using ctx_t = llama_kv_cache_dsa_context;

    if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                [&]() { return n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0); },
                a.get(), b.get())) {
        return ctx;
    }

    return std::make_unique<ctx_t>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

void llama_kv_cache_dsa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    a->state_read(io, seq_id, flags);

    try {
        b->state_read(io, seq_id, flags);
    } catch (...) {
        // a failed restore leaves nothing behind
        a->state_clear(seq_id);

        throw;
    }
}
