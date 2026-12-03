#pragma once

#include "llama-kv-cache-iswa.h"

//
// llama_kv_cache_msa: one cache for the K/V tensors and one for the keys of the MSA indexer
//

// The model graph runs the MSA block selection over token positions. It relates them to the cells of the
// cache only through the per-ubatch maps that the context fills.

class llama_kv_cache_msa_context;

class llama_kv_cache_msa :
    public llama_memory_pair<llama_kv_cache_msa, llama_kv_cache_msa_context, llama_kv_cache, llama_kv_cache, false> {
public:
    llama_kv_cache_msa(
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
        const  layer_reuse_cb & reuse);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_kv_cache * get_base() const { return get_first(); }
    llama_kv_cache * get_idx () const { return get_second(); }

    uint32_t       get_n_seq_max() const { return n_seq_max; }
    uint32_t       get_n_swa()     const { return n_swa; }
    llama_swa_type get_swa_type()  const { return swa_type; }

private:
    // the indexer cache only keeps a reference to its hparams
    llama_hparams hparams_idx;

    const uint32_t n_stream;
    const uint32_t n_seq_max;

    const uint32_t       n_swa;
    const llama_swa_type swa_type;
};

class llama_kv_cache_msa_context : public llama_kv_cache_pair_context<llama_kv_cache_msa> {
public:
    using llama_kv_cache_pair_context::llama_kv_cache_pair_context;

    const llama_kv_cache_context * get_base() const { return get_a(); }
    const llama_kv_cache_context * get_idx () const { return get_b(); }

    // number of positions that the block selection tensors cover: past the largest position in the cache, padded
    uint32_t get_n_pos() const;

    // The maps are read from the cells of the base cache and assume one sequence per stream.
    // Entries without a cell of the sequence are 0, the consumer has to mask them.

    // dst [n_kv, n_stream] I32: position of each cell, divided by div
    void set_input_cell_pos(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t div) const;
    // dst [n_pos, n_stream] I32 or F32: cell of each position
    void set_input_pos_slot(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    // dst [n_pos, n_tokens] F32: 0 for the positions that the token attends to, else -inf
    void set_input_pos_mask(ggml_tensor * dst, const llama_ubatch * ubatch) const;
};
