#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>

llama_memory_hybrid_base::llama_memory_hybrid_base(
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
const layer_filter_cb & filter_recr) :
    mem_attn(attn),
    mem_recr(new llama_memory_recurrent(
        model, no_alloc, type_r, type_s, offload, rs_size, n_seq_max, n_rs_seq, rs_replay,
        filter_or(filter_recr, model.hparams, true))) {}

llama_memory_i::layer_filter_cb llama_memory_hybrid_base::filter_or(const layer_filter_cb & filter, const llama_hparams & hparams, bool recr) {
    if (filter) {
        return filter;
    }

    return [&hparams, recr](int32_t il) { return hparams.is_recr(il) == recr; };
}

bool llama_memory_hybrid_base::split_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool unified,
        std::vector<llama_ubatch> & ubatches) {
    if (!mem_recr->split_batch(balloc, n_ubatch, embd_all, !unified, ubatches)) {
        return false;
    }

    if (!mem_recr->prepare(ubatches)) {
        LLAMA_LOG_ERROR("init_batch: failed to prepare recurrent ubatches\n");
        return false;
    }

    return true;
}

bool llama_memory_hybrid_base::get_can_shift() const {
    // the recurrent memory can always shift
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid_base::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid_base::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // the recurrent memory goes first: it can refuse, and then nothing has changed
    return mem_recr->seq_rm(seq_id, p0, p1) && mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_base::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid_base::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid_base::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid_base::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

// the positions that both memories hold

llama_pos llama_memory_hybrid_base::seq_pos_min(llama_seq_id seq_id) const {
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid_base::seq_pos_max(llama_seq_id seq_id) const {
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_base::memory_breakdown() const {
    auto mb = mem_attn->memory_breakdown();
    for (const auto & [buft, size] : mem_recr->memory_breakdown()) {
        mb[buft] += size;
    }
    return mb;
}

void llama_memory_hybrid_base::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid_base::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    mem_attn->state_read(io, seq_id, flags);
    mem_recr->state_read(io, seq_id, flags);
}

// the first failure, else whether either has an update
static llama_memory_status status_of(llama_memory_status attn, llama_memory_status recr) {
    for (const llama_memory_status status : { attn, recr }) {
        if (status == LLAMA_MEMORY_STATUS_FAILED_PREPARE || status == LLAMA_MEMORY_STATUS_FAILED_COMPUTE) {
            return status;
        }
    }

    return attn == LLAMA_MEMORY_STATUS_SUCCESS || recr == LLAMA_MEMORY_STATUS_SUCCESS ?
        LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

llama_memory_hybrid_context_base::llama_memory_hybrid_context_base(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context_base::llama_memory_hybrid_context_base(
             llama_memory_context_ptr   attn,
             llama_memory_context_ptr   recr,
    const std::vector<llama_ubatch> & ubatches) :
    ubatches(ubatches),
    ctx_attn(std::move(attn)),
    ctx_recr(std::move(recr)),
    status(status_of(ctx_attn->get_status(), ctx_recr->get_status())) {}

bool llama_memory_hybrid_context_base::next() {
    ctx_attn->next();
    ctx_recr->next();

    return ++i_next < ubatches.size();
}

bool llama_memory_hybrid_context_base::apply() {
    const bool res_attn = ctx_attn->apply();
    const bool res_recr = ctx_recr->apply();

    return res_attn && res_recr;
}

llama_memory_hybrid::llama_memory_hybrid(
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
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr) :
    llama_memory_hybrid_base(
        new llama_kv_cache(
            model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_or(filter_attn, model.hparams, false), nullptr, nullptr),
        model, no_alloc, type_r, type_s, rs_size, n_seq_max, n_rs_seq, rs_replay, offload, filter_recr) {}

bool llama_memory_hybrid::prepare_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all,
        std::vector<llama_ubatch> & ubatches, llama_kv_cache::slot_info_vec_t & sinfos_attn) {
    if (!split_batch(balloc, n_ubatch, embd_all, get_mem_attn()->get_n_stream() == 1, ubatches)) {
        return false;
    }

    sinfos_attn = get_mem_attn()->prepare(ubatches);
    if (sinfos_attn.empty()) {
        LLAMA_LOG_ERROR("init_batch: failed to prepare attention ubatches\n");
        return false;
    }

    return true;
}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    std::vector<llama_ubatch> ubatches;
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    if (!prepare_batch(balloc, n_ubatch, embd_all, ubatches, sinfos_attn)) {
        return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    return std::make_unique<llama_memory_hybrid_context>(this, std::move(sinfos_attn), std::move(ubatches));
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    mem_attn->state_read(io, seq_id, flags);

    try {
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        get_mem_attn()->state_clear(seq_id);

        throw;
    }
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return static_cast<llama_kv_cache *>(mem_attn.get());
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) :
    llama_memory_hybrid_context_base(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    llama_memory_hybrid_context_base(mem->get_mem_attn()->init_full(), mem->get_mem_recr()->init_full()) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    llama_memory_hybrid_context_base(
        mem->get_mem_attn()->init_update(lctx, optimize),
        mem->get_mem_recr()->init_update(lctx, optimize)) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    llama_memory_hybrid_context_base(
        llama_memory_context_ptr(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), ubatches)),
        llama_memory_context_ptr(new llama_memory_recurrent_context(mem->get_mem_recr(), ubatches)),
        ubatches) {}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}
