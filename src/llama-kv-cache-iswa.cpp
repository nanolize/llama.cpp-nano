#include "llama-kv-cache-iswa.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>

uint32_t llama_kv_cache_swa_size(const char * func, const llama_hparams & hparams, bool swa_full, bool unified,
        uint32_t kv_size, uint32_t n_seq_max, uint32_t n_ubatch) {
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                func, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        return kv_size;
    }

    // padded to 256 for performance (https://github.com/ggml-org/llama.cpp/issues/17037)
    return GGML_PAD(std::min(kv_size, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);
}

llama_memory_i::layer_filter_cb llama_kv_cache_swa_filter(
        const llama_hparams & hparams, const llama_memory_i::layer_filter_cb & filter, bool swa) {
    return [hp = &hparams, filter, swa](int32_t il) {
        return (!filter || filter(il)) && hp->is_swa(il) == swa;
    };
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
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
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    llama_kv_cache_iswa(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share) {
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) : unified(unified) {
    const uint32_t size_swa = llama_kv_cache_swa_size(__func__, hparams, swa_full, unified, kv_size, n_seq_max, n_ubatch);

    const auto * other = static_cast<llama_kv_cache_iswa *>(mem_other);

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, kv_size);

    a = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, other ? other->get_base() : nullptr,
            llama_kv_cache_swa_filter(model.hparams, filter, false), reuse, share);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    b = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v, v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, other ? other->get_swa() : nullptr,
            llama_kv_cache_swa_filter(model.hparams, filter, true), reuse, share);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    using ctx_t = llama_kv_cache_iswa_context;

    // a simple split mixes the sequences, which only a single stream can hold
    if (unified) {
        if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                    [&]() { return balloc.split_simple(n_ubatch); }, a.get(), b.get())) {
            return ctx;
        }
    }

    if (auto ctx = llama_kv_cache_split<ctx_t>(this, balloc,
                [&]() { return embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0); },
                a.get(), b.get())) {
        return ctx;
    }

    return std::make_unique<ctx_t>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}
