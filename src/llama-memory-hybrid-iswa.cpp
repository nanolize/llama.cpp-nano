#include "llama-memory-hybrid-iswa.h"

#include "llama-impl.h"
#include "llama-model.h"

llama_memory_hybrid_iswa::llama_memory_hybrid_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   swa_full,
                 uint32_t   kv_size,
                 uint32_t   n_ubatch,
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr) :
    llama_memory_hybrid_base(
        new llama_kv_cache_iswa(
            model, no_alloc, type_k, type_v, v_trans, offload, swa_full, unified, kv_size, n_seq_max, n_ubatch,
            nullptr, filter_or(filter_attn, model.hparams, false), nullptr, nullptr),
        model, no_alloc, type_r, type_s, rs_size, n_seq_max, n_rs_seq, false, offload, filter_recr) {}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    std::vector<llama_ubatch> ubatches;

    if (split_batch(balloc, n_ubatch, embd_all, get_mem_attn()->get_base()->get_n_stream() == 1, ubatches)) {
        auto sinfos_base = get_mem_attn()->get_base()->prepare(ubatches);
        auto sinfos_swa  = sinfos_base.empty() ? sinfos_base : get_mem_attn()->get_swa()->prepare(ubatches);

        if (!sinfos_swa.empty()) {
            return std::make_unique<llama_memory_hybrid_iswa_context>(
                    this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
        }

        LLAMA_LOG_ERROR("%s: failed to prepare attention %s ubatches\n", __func__, sinfos_base.empty() ? "base" : "swa");
    }

    return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_full() {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this, lctx, optimize);
}

llama_kv_cache_iswa * llama_memory_hybrid_iswa::get_mem_attn() const {
    return static_cast<llama_kv_cache_iswa *>(mem_attn.get());
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_status status) :
    llama_memory_hybrid_context_base(status) {}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_hybrid_iswa * mem) :
    llama_memory_hybrid_context_base(mem->get_mem_attn()->init_full(), mem->get_mem_recr()->init_full()) {}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
        llama_memory_hybrid_iswa * mem,
                   llama_context * lctx,
                            bool   optimize) :
    llama_memory_hybrid_context_base(
        mem->get_mem_attn()->init_update(lctx, optimize),
        mem->get_mem_recr()->init_update(lctx, optimize)) {}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
       llama_memory_hybrid_iswa * mem,
                slot_info_vec_t   sinfos_base,
                slot_info_vec_t   sinfos_swa,
      std::vector<llama_ubatch>   ubatches) :
    llama_memory_hybrid_context_base(
        llama_memory_context_ptr(new llama_kv_cache_iswa_context(mem->get_mem_attn(), std::move(sinfos_base), std::move(sinfos_swa), ubatches)),
        llama_memory_context_ptr(new llama_memory_recurrent_context(mem->get_mem_recr(), ubatches)),
        ubatches) {}

const llama_kv_cache_iswa_context * llama_memory_hybrid_iswa_context::get_attn() const {
    return static_cast<const llama_kv_cache_iswa_context *>(ctx_attn.get());
}
