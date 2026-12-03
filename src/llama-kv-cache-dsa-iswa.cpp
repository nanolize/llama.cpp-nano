#include "llama-kv-cache-dsa-iswa.h"

#include "llama-impl.h"
#include "llama-model.h"

llama_kv_cache_dsa_iswa::llama_kv_cache_dsa_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
    const layer_filter_cb & filter_mla,
    const layer_filter_cb & filter_lid,
    const  layer_reuse_cb & reuse) : unified(unified) {
    const auto & hparams = model.hparams;

    const uint32_t size_swa = llama_kv_cache_swa_size(__func__, hparams, swa_full, unified, kv_size, n_seq_max, n_ubatch);

    LLAMA_LOG_INFO("%s: creating DSA KV cache, size = %u cells\n", __func__, kv_size);

    a = std::make_unique<llama_kv_cache_dsa>(
            model, no_alloc, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, llama_kv_cache_swa_filter(hparams, filter_mla, false), filter_lid, reuse);

    LLAMA_LOG_INFO("%s: creating SWA KV cache, size = %u cells\n", __func__, size_swa);

    b = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, nullptr, llama_kv_cache_swa_filter(hparams, filter_mla, true), reuse, nullptr);
}

llama_memory_context_ptr llama_kv_cache_dsa_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool) {
    using ctx_t = llama_kv_cache_dsa_iswa_context;

    // a simple split mixes the sequences, which only a single stream can hold
    if (unified) {
        if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                    [&]() { return balloc.split_simple(n_ubatch); }, a->get_mla(), a->get_lid(), b.get())) {
            return ctx;
        }
    }

    if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                [&]() { return balloc.split_equal(n_ubatch, !unified, 0); }, a->get_mla(), a->get_lid(), b.get())) {
        return ctx;
    }

    return std::make_unique<ctx_t>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}
