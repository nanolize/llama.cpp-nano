#pragma once

#include "llama-kv-cache-dsa.h"

//
// llama_kv_cache_dsa_iswa: a llama_kv_cache_dsa for the full-attention (DSA) layers and a cache for the SWA layers
//

class llama_kv_cache_dsa_iswa_context;

class llama_kv_cache_dsa_iswa :
    public llama_memory_pair<llama_kv_cache_dsa_iswa, llama_kv_cache_dsa_iswa_context, llama_kv_cache_dsa, llama_kv_cache, true> {
public:
    llama_kv_cache_dsa_iswa(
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
        const  layer_reuse_cb & reuse);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_kv_cache_dsa * get_dsa() const { return get_first(); }
    llama_kv_cache     * get_swa() const { return get_second(); }

private:
    const bool unified;
};

class llama_kv_cache_dsa_iswa_context :
    public llama_memory_context_pair<llama_kv_cache_dsa_iswa, llama_kv_cache_dsa_context, llama_kv_cache_context> {
public:
    using llama_memory_context_pair::llama_memory_context_pair;

    // batch processing context
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv,
            slot_info_vec_t sinfos_mla,
            slot_info_vec_t sinfos_lid,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches) :
        llama_memory_context_pair(kv,
                std::make_unique<llama_kv_cache_dsa_context>(kv->get_dsa(), std::move(sinfos_mla), std::move(sinfos_lid), ubatches),
                std::make_unique<llama_kv_cache_context>(kv->get_swa(), std::move(sinfos_swa), ubatches),
                std::move(ubatches)) {}

    const llama_kv_cache_dsa_context * get_dsa() const { return get_a(); }
    const llama_kv_cache_context     * get_swa() const { return get_b(); }
};
