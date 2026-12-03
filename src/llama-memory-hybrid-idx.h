#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

// llama_memory_hybrid plus a cache of one indexer key per token, for sparse attention.
// The indexer cache mirrors the attention cache (size, streams, slots): cell j is the same token in both.
// With a pooled indexer (indexer_kpool > 0), a row holds the per-token part and then the pooled key of the
// pool that the token is the last member of.
class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx); // null: no indexer cache

    ~llama_memory_hybrid_idx() = default;

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // the indexer section follows the state of llama_memory_hybrid
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    llama_kv_cache * get_mem_idx() const; // nullptr without indexer

    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // pools are kpool consecutive cells of a sequence, instead of kpool consecutive positions
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of each sequence form which pool. Pools are fixed relative to the first position of the
    // sequence, so decoding only appends to the layout; a sequence edit rebuilds it from the stale position.
    struct kpool_layout {
        struct seq {
            llama_pos pos_min = 0;
            uint32_t  strm    = 0;
            std::vector<std::pair<llama_pos, uint32_t>> cells; // (position, cell in the stream), sorted
            std::vector<uint32_t> pools;                       // index in cells of the first member of each pool
            size_t j_next = 0;                                 // where the search for pools continues
        };

        std::array<seq, LLAMA_MAX_SEQ> seqs;

        uint32_t n_pool_real = 0; // pools of all sequences
    };

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // per sequence, the position from which the pooled keys in the cache are stale; POS_CLEAN if none is
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // empties seq_id (everything if negative) in all three caches
    void state_drop(llama_seq_id seq_id);

    // seq_id < 0 stales every sequence
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position that an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    // the indexer cache refers to its hparams: one key head per layer and no values
    llama_hparams hparams_idx;

    std::unique_ptr<llama_kv_cache> mem_idx;

    std::unique_ptr<kpool_layout> kpool_lay;

    stale_pos_t mem_idx_stale = stale_pos_clean();
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    // the two parts of the rows of a pooled indexer cache, over the cells of all streams
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        // n_embd: size of the pooled key, the last part of a row of k
        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // full cache
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    bool next()  override;
    bool apply() override;

    const llama_kv_cache_context * get_idx() const; // nullptr without indexer

    // streams of the slot of the current ubatch
    uint32_t get_n_stream() const;

    // Pooled indexer; valid once apply() has run for the current ubatch.
    uint32_t get_n_kpool    () const; // pools scored, padded: the last one is never a real pool
    uint32_t get_n_kpool_new() const; // pools to pool again in this ubatch, padded to a stable count >= 1
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;

    // pool_cells    I32 [n_kpool]             row of the pooled key of each scored pool, over all streams
    // pool_idxs     I32 [kpool, n_kpool]      member cells in the stream, n_kv for a padded pool
    // pool_mask     F16/F32 [n_kpool, n_tokens]  0 for the complete pools the token sees, else -inf
    // tail_idxs     I32 [kpool - 1, n_tokens] cells of the incomplete pool at the token, backwards from it, n_kv if absent
    // sel_mask      F32 [n_sel, 1, 1, n_tokens] or null: 0 for the selection slots that hold a cell, else -inf
    // new_pool_idxs I32 [kpool*n_kpool_new]   member rows of the pools to pool again
    // new_pool_rep  I64 [n_kpool_new]         rows their pooled keys are written to
    // new_pool_pos  I32 [4*n_kpool_new] or null: M-RoPE position of the first member of each new pool
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

private:
    // which pools of the layout the current ubatch pools again
    struct kpool_state {
        // a mark is valid if it equals generation, which changes with every ubatch
        std::vector<uint32_t> is_new;  // per pool of the layout
        std::vector<uint32_t> rep_gen; // per row of the cache, so that pools shared by sequences are marked once
        uint32_t generation = 0;

        uint32_t n_pool_real = 0;
        uint32_t n_pool_ub   = 0; // pools of the sequences of the ubatch
        uint32_t n_new       = 0;
        uint32_t n_new_g     = 1; // n_new as the graph sees it
    };

    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // the context has an indexer with pools, and is not an update
    bool kpool_track() const;

    llama_memory_hybrid_idx * mem = nullptr;

    // the members below are initialised in this order, ctx_idx takes the slot infos last

    const std::vector<uint32_t> ns_ubatch; // streams per ubatch

    // by-order pools only: token s*n + i of ubatch u is in cell idxs[s][i] of sinfos_kpool[u]
    const slot_info_vec_t sinfos_kpool;

    const llama_memory_context_ptr ctx_idx;

    kpool_state kpool_st;

    size_t i_kpool = SIZE_MAX; // the ubatch kpool_st was built for

    // taken at creation: the first ubatch pools the stale positions again
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
