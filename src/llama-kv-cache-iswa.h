#pragma once

#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"

#include <array>
#include <cassert>
#include <memory>
#include <tuple>
#include <vector>

// The first part of this file is shared by the memories made of two child memories that receive the same
// sequence operations and ubatches: llama_kv_cache_iswa below and the dsa, dsa-iswa and msa caches.

// the ubatches that `split` yields until it returns an empty one
template <typename F>
std::vector<llama_ubatch> llama_batch_split_all(llama_batch_allocr & balloc, F split) {
    balloc.split_reset();

    std::vector<llama_ubatch> ubatches;
    for (auto ubatch = split(); ubatch.n_tokens > 0; ubatch = split()) {
        ubatches.push_back(std::move(ubatch));
    }

    return ubatches;
}

// Ctx(mem, slots of the ubatches in each of kvs..., ubatches) for the batch split by `split`
// null if the split leaves tokens out or one of the caches has no room
template <typename Ctx, typename M, typename F, typename... KV>
llama_memory_context_ptr llama_kv_cache_split(M * mem, llama_batch_allocr & balloc, F split, KV *... kvs) {
    auto ubatches = llama_batch_split_all(balloc, split);
    if (balloc.get_n_used() < balloc.get_n_tokens()) {
        return nullptr;
    }

    std::array<llama_kv_cache::slot_info_vec_t, sizeof...(KV)> sinfos;
    size_t n = 0;
    for (llama_kv_cache * kv : { kvs... }) {
        if ((sinfos[n++] = kv->prepare(ubatches)).empty()) {
            return nullptr;
        }
    }

    return std::apply([&](auto &... s) -> llama_memory_context_ptr {
        return std::make_unique<Ctx>(mem, std::move(s)..., std::move(ubatches));
    }, sinfos);
}

// M: the derived memory, Ctx: its context, pos_from_b: which child answers seq_pos_min/max
template <typename M, typename Ctx, typename A, typename B, bool pos_from_b>
class llama_memory_pair : public llama_memory_i {
public:
    llama_memory_context_ptr init_full() override {
        return std::make_unique<Ctx>(static_cast<M *>(this));
    }

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override {
        return std::make_unique<Ctx>(static_cast<M *>(this), lctx, optimize);
    }

    bool get_can_shift() const override {
        return a->get_can_shift() && b->get_can_shift() && a->get_size() == b->get_size();
    }

    void clear(bool data) override {
        a->clear(data);
        b->clear(data);
    }

    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override {
        const bool res = a->seq_rm(seq_id, p0, p1);
        return b->seq_rm(seq_id, p0, p1) && res;
    }

    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override {
        a->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        b->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }

    void seq_keep(llama_seq_id seq_id) override {
        a->seq_keep(seq_id);
        b->seq_keep(seq_id);
    }

    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override {
        a->seq_add(seq_id, p0, p1, shift);
        b->seq_add(seq_id, p0, p1, shift);
    }

    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override {
        a->seq_div(seq_id, p0, p1, d);
        b->seq_div(seq_id, p0, p1, d);
    }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override {
        return pos_from_b ? b->seq_pos_min(seq_id) : a->seq_pos_min(seq_id);
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const override {
        return pos_from_b ? b->seq_pos_max(seq_id) : a->seq_pos_max(seq_id);
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        auto mb = a->memory_breakdown();
        for (const auto & [buft, size] : b->memory_breakdown()) {
            mb[buft] += size;
        }
        return mb;
    }

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override {
        a->state_write(io, seq_id, flags);
        b->state_write(io, seq_id, flags);
    }

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override {
        a->state_read(io, seq_id, flags);
        b->state_read(io, seq_id, flags);
    }

    A * get_first()  const { return a.get(); }
    B * get_second() const { return b.get(); }

    uint32_t get_size() const { return a->get_size(); }

protected:
    std::unique_ptr<A> a;
    std::unique_ptr<B> b;
};

// CA, CB: the context types of the children of M
template <typename M, typename CA, typename CB>
class llama_memory_context_pair : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_memory_context_pair(llama_memory_status status) : status(status) {}

    // full-cache context
    llama_memory_context_pair(M * kv) :
        llama_memory_context_pair(kv, kv->get_first()->init_full(), kv->get_second()->init_full()) {}

    // update context
    llama_memory_context_pair(M * kv, llama_context * lctx, bool optimize) :
        llama_memory_context_pair(kv,
                kv->get_first()->init_update(lctx, optimize), kv->get_second()->init_update(lctx, optimize)) {}

    bool next() override {
        assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

        ctx_a->next();
        ctx_b->next();

        return ++i_next < ubatches.size();
    }

    bool apply() override {
        assert(!llama_memory_status_is_fail(status));

        const bool res = ctx_a->apply();
        return ctx_b->apply() && res;
    }

    llama_memory_status get_status() const override {
        return status;
    }

    const llama_ubatch & get_ubatch() const override {
        assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

        return ubatches[i_next];
    }

protected:
    // ubatches is an rvalue reference so that the arguments building the child contexts can still copy it
    llama_memory_context_pair(M * kv, llama_memory_context_ptr ctx_a, llama_memory_context_ptr ctx_b,
            std::vector<llama_ubatch> && ubatches = {}) :
        kv(kv),
        ubatches(std::move(ubatches)),
        ctx_a(std::move(ctx_a)),
        ctx_b(std::move(ctx_b)),
        status(llama_memory_status_combine(this->ctx_a->get_status(), this->ctx_b->get_status())) {}

    const CA * get_a() const {
        assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

        return static_cast<const CA *>(ctx_a.get());
    }

    const CB * get_b() const {
        assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

        return static_cast<const CB *>(ctx_b.get());
    }

    M * const kv = nullptr;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_a;
    const llama_memory_context_ptr ctx_b;

    const llama_memory_status status;
};

// context of a memory whose two children are plain KV caches
template <typename M>
class llama_kv_cache_pair_context : public llama_memory_context_pair<M, llama_kv_cache_context, llama_kv_cache_context> {
    using base_t = llama_memory_context_pair<M, llama_kv_cache_context, llama_kv_cache_context>;

public:
    using base_t::base_t;

    // batch processing context
    llama_kv_cache_pair_context(
            M * kv,
            llama_kv_cache::slot_info_vec_t sinfos_a,
            llama_kv_cache::slot_info_vec_t sinfos_b,
            std::vector<llama_ubatch> ubatches) :
        base_t(kv,
                std::make_unique<llama_kv_cache_context>(kv->get_first(),  std::move(sinfos_a), ubatches),
                std::make_unique<llama_kv_cache_context>(kv->get_second(), std::move(sinfos_b), ubatches),
                std::move(ubatches)) {}
};

// size of the cache of the SWA layers beside a cache of kv_size cells; `func` prefixes the log
uint32_t llama_kv_cache_swa_size(const char * func, const llama_hparams & hparams, bool swa_full, bool unified,
        uint32_t kv_size, uint32_t n_seq_max, uint32_t n_ubatch);

// `filter` (if set) restricted to the SWA layers, or to the other layers
llama_memory_i::layer_filter_cb llama_kv_cache_swa_filter(
        const llama_hparams & hparams, const llama_memory_i::layer_filter_cb & filter, bool swa);

//
// llama_kv_cache_iswa: one cache for the non-SWA layers of the model and one for the SWA layers
//

class llama_kv_cache_iswa_context;

class llama_kv_cache_iswa :
    public llama_memory_pair<llama_kv_cache_iswa, llama_kv_cache_iswa_context, llama_kv_cache, llama_kv_cache, true> {
public:
    llama_kv_cache_iswa(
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
        const  layer_share_cb & share);

    // hparams: what the caches are sized from, which layers are SWA is always read from the model
    llama_kv_cache_iswa(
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
        const  layer_share_cb & share);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_kv_cache * get_base() const { return get_first(); }
    llama_kv_cache * get_swa () const { return get_second(); }

private:
    const bool unified;
};

class llama_kv_cache_iswa_context : public llama_kv_cache_pair_context<llama_kv_cache_iswa> {
public:
    using llama_kv_cache_pair_context::llama_kv_cache_pair_context;

    const llama_kv_cache_context * get_base() const { return get_a(); }
    const llama_kv_cache_context * get_swa()  const { return get_b(); }
};
