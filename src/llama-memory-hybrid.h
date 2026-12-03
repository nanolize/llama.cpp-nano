#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <vector>

// An attention cache for the attention layers beside a recurrent memory for the recurrent layers.
// What llama_memory_hybrid and llama_memory_hybrid_iswa share; the derived class knows the type of the cache.
class llama_memory_hybrid_base : public llama_memory_i {
public:
    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // the attention cache first, then the recurrent memory
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    llama_memory_recurrent * get_mem_recr() const { return mem_recr.get(); }

protected:
    // takes the attention cache; filter_recr defaults to the recurrent layers
    llama_memory_hybrid_base(
           llama_memory_i * attn,
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
    const layer_filter_cb & filter_recr);

    // filter, or if it is null the layers that are recurrent (recr) or the ones that are not
    static layer_filter_cb filter_or(const layer_filter_cb & filter, const llama_hparams & hparams, bool recr);

    // Splits the batch and prepares the ubatches in the recurrent memory; false on failure.
    // unified: the attention cache has a single stream, so a ubatch may mix the sequences.
    bool split_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool unified,
            std::vector<llama_ubatch> & ubatches);

    const std::unique_ptr<llama_memory_i> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;
};

class llama_memory_hybrid_context_base : public llama_memory_context_i {
public:
    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override { return ubatches[i_next]; }

    const llama_memory_recurrent_context * get_recr() const {
        return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
    }

protected:
    explicit llama_memory_hybrid_context_base(llama_memory_status status);

    // the contexts of the two memories for the same ubatches (none for a full cache or an update)
    llama_memory_hybrid_context_base(
                 llama_memory_context_ptr   attn,
                 llama_memory_context_ptr   recr,
        const std::vector<llama_ubatch> & ubatches = {});

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;

    const llama_memory_status status;
};

class llama_memory_hybrid : public llama_memory_hybrid_base {
public:
    llama_memory_hybrid(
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
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr);

    ~llama_memory_hybrid() = default;

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    // a restore that fails in the recurrent memory leaves the sequence empty in both
    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    llama_kv_cache * get_mem_attn() const;

protected:
    // split_batch(), then the slots of the ubatches in the attention cache
    bool prepare_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all,
            std::vector<llama_ubatch> & ubatches, llama_kv_cache::slot_info_vec_t & sinfos_attn);
};

class llama_memory_hybrid_context : public llama_memory_hybrid_context_base {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    explicit llama_memory_hybrid_context(llama_memory_status status);

    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem);

    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    const llama_kv_cache_context * get_attn() const;
};
