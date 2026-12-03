#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

// device copy of the memory tensors of a sequence (LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org; // views of the memory tensors
    std::vector<ggml_tensor *> cpy; // their copies in buf
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserves the scheduler for the worst-case graphs, if a setting that shapes the graph changed
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp.tensor; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn.tensor; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode takes entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows are read from the h_nextn device buffer of ctx_src
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // applies mctx (if any), then builds or reuses the graph of the ubatch and computes it
    // returns nullptr with the reason in ret unless ret is GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

    //
    // graph
    //

    uint32_t graph_max_nodes() const;

    // a graph result that is free between decodes, e.g. for the graph of a memory update
    llm_graph_result * get_gf_res_reserve() const;

    // starts the computation, the result is that of ggml_backend_sched_graph_compute_async
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserves the graph of a placeholder ubatch of this size; split_only: no allocation, sizes then
    // receives the buffer size each backend would need
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    // rows that a graph of this context writes on the device of the model output and that a graph of
    // another context reads there, ordered by events instead of a synchronization with the host:
    //   ev_written - recorded by this context after a batch, waited on by the reader
    //   ev_read    - recorded by the reader after its batch, waited on by this context
    struct device_rows {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor *           tensor  = nullptr;
        ggml_backend_dev_t      dev     = nullptr;
        ggml_backend_t          backend = nullptr;

        ggml_backend_event_ptr ev_written;
        ggml_backend_event_ptr ev_read;
        bool written_recorded = false;
        bool read_recorded    = false;

        // frees the buffer, the events stay
        void release();

        bool alloc(int64_t n_embd, int64_t n_rows, const char * name, ggml_backend_buffer_type_t buft);
    };

    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;
    };

    // returns the number of outputs there is room for, 0 if the buffer cannot be allocated
    uint32_t output_reserve(int32_t n_outputs);

    // applies the pending row swaps that put the outputs in batch order
    void output_reorder();

    // output row of batch index i, or of the -i-th last output for i < 0; throws if there is none
    int64_t output_resolve_row(int32_t i) const;

    // async copy of the first n_rows rows of t (n_row floats each) to the rows of dst from row0
    void extract_rows(ggml_tensor * t, const buffer_view<float> & dst, size_t n_row, int64_t row0, int64_t n_rows);

    // async copy of the embeddings of a ubatch as the pooling type asks: rows from row0, or one vector per sequence
    void extract_embd(ggml_tensor * t_embd, const llama_ubatch & ubatch, int64_t row0);

    // async copy of the enabled layer inputs to their host buffers, false if there are none
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    float * sampled_row(const buffer_view<float> & rows, const std::vector<uint32_t> & counts, int32_t idx, const char * func, const char * what);
    size_t  sampled_count(bool has_data, const std::vector<uint32_t> & counts, int32_t idx, const char * func, const char * what, size_t n_default);

    // (re)allocate the device buffers for the settings in cparams, which fall back to host copies on failure
    void layer_inp_dev_alloc();
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;
    bool backends_support_buffer_of(const ggml_tensor * t) const;

    // the result for the next ubatch: one for ubatches with outputs and one for those without
    llm_graph_result * get_gf_res_prev();
    void reset_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // keeps the current scheduler when it serves these parameters
    void sched_new(const sched_params & params);

    // copies only the experts that MUL_MAT_ID selects, and serves the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // turns off each fused op left on automatic whose node is scheduled on another device than its layer
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross;

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // views into buf_output
    buffer_view<float> logits     = {nullptr, 0}; // [n_outputs][n_vocab]
    buffer_view<float> embd       = {nullptr, 0}; // [n_outputs][n_embd_out], pooling type NONE
    buffer_view<float> embd_nextn = {nullptr, 0}; // [n_outputs or n_tokens][n_embd_out], hidden state before the output norm
    std::vector<buffer_view<float>> embd_layer_inp; // per layer: [n_tokens][n_embd]

    std::vector<int32_t> embd_batch_idxs; // batch index of each row that was extracted per token

    struct sampling_info {
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        // values in each output row
        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // pooled embeddings, pooling type other than NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // of the last reserved graph
    uint32_t n_outputs = 0;       // of the current ubatch, of the batch once it is decoded

    std::vector<int32_t> output_ids; // batch index -> output row, -1 if none

    std::vector<std::pair<uint32_t, uint32_t>> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // of the reserved graph; true before the first reserve, which follows the first output_reserve()
    bool graph_has_logits = true;

    // of sched_copy_experts during one graph computation
    struct {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    } copy_experts;

    // reallocations of a graph whose backend assignment was unchanged, by same or changed graph size
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // per backend, for the compute buffers
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size;

    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    // the result of gf_res_prev whose graph is allocated in the scheduler
    llm_graph_result * gf_res_prev_active = nullptr;

    ggml_backend_buffer_ptr buf_output;

    device_rows layer_inp; // [n_layer_inp*n_embd, n_batch], row = batch index
    device_rows h_nextn;   // [n_embd_out, n_batch + n_seq_max], row n_batch + s is set by the host for sequence s

    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    bool graph_reuse_disable = false; // env LLAMA_GRAPH_REUSE_DISABLE

    bool hadamard_verified = false;

    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // tokens of the batches of more than one token
    mutable int32_t n_eval   = 0; // batches of one token

    mutable int32_t n_reused = 0; // graphs
};
