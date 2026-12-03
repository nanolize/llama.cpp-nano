#pragma once

#include "llama-kv-cache-iswa.h"

//
// llama_kv_cache_dsa: one cache for the keys of the model and one for the keys of its lightning indexer
//

class llama_kv_cache_dsa_context;

class llama_kv_cache_dsa :
    public llama_memory_pair<llama_kv_cache_dsa, llama_kv_cache_dsa_context, llama_kv_cache, llama_kv_cache, false> {
public:
    llama_kv_cache_dsa(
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
        const  layer_reuse_cb & reuse);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    llama_kv_cache * get_mla() const { return get_first(); }
    llama_kv_cache * get_lid() const { return get_second(); }

private:
    // the indexer cache only keeps a reference to its hparams
    llama_hparams hparams_lid;

    const uint32_t n_stream;
};

class llama_kv_cache_dsa_context : public llama_kv_cache_pair_context<llama_kv_cache_dsa> {
public:
    using llama_kv_cache_pair_context::llama_kv_cache_pair_context;

    const llama_kv_cache_context * get_mla() const { return get_a(); }
    const llama_kv_cache_context * get_lid() const { return get_b(); }
};
