#pragma once

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <array>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

// Rolling state of a DSV4 compressor: per layer, the KV and score rows of the last state_size positions of
// each stream, followed by n_rs_seq rollback snapshots of them.
class llama_dsv4_comp_state {
public:
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // stream copies requested by seq_cp(), applied by the next update context
    stream_copy_info sc_info;

    llama_dsv4_comp_state(
            const llama_model & model,
                         bool   no_alloc,
                         bool   offload,
                         bool   unified,
                     uint32_t   n_seq_max,
                     uint32_t   ratio,
                     uint32_t   state_size,
                     uint32_t   n_embd_state,
                     uint32_t   n_rs_seq,
                   const char * name,
        const llama_memory_i::layer_filter_cb & filter);

    // seq_id < 0: all streams
    void clear(llama_seq_id seq_id, bool data);
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void apply_copies(const stream_copy_info & sc_info) const;

    uint32_t get_ratio()      const { return ratio; }
    bool     is_overlap()     const { return state_size == 2*ratio; } // V4 CSA: 2*ratio rows of twice the width
    uint32_t get_state_size() const { return state_size; }
    uint32_t get_n_stream()   const { return n_stream; }
    uint32_t get_n_rs_seq()   const { return n_rs_seq; }
    uint32_t get_n_rows()     const { return state_size*n_stream; }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const { return ctxs_bufs.memory_breakdown(); }

    // rs_idx [n_seq_max]: the rollback snapshot to write in place of the current state of each sequence, 0 = none
    void state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, const std::vector<uint32_t> & rs_idx) const;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    // the current rows [n_embd_state, get_n_rows()], _all: with the rollback snapshots after them
    ggml_tensor * get_kv       (ggml_context * ctx, int32_t il) const { return view(ctx, il, KV,    false); }
    ggml_tensor * get_score    (ggml_context * ctx, int32_t il) const { return view(ctx, il, SCORE, false); }
    ggml_tensor * get_kv_all   (ggml_context * ctx, int32_t il) const { return view(ctx, il, KV,    true); }
    ggml_tensor * get_score_all(ggml_context * ctx, int32_t il) const { return view(ctx, il, SCORE, true); }

    // idxs: rows of the _all view
    ggml_tensor * cpy_kv(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const {
        return ggml_set_rows(ctx, get_kv_all(ctx, il), cur, idxs);
    }
    ggml_tensor * cpy_score(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, int32_t il) const {
        return ggml_set_rows(ctx, get_score_all(ctx, il), cur, idxs);
    }

private:
    enum { KV, SCORE, N_KIND };

    struct layer {
        uint32_t il;

        // [n_embd_state, state_size, n_stream*(1 + n_rs_seq)]
        std::array<ggml_tensor *, N_KIND> state;

        // views of the current rows of each stream
        std::array<std::vector<ggml_tensor *>, N_KIND> stream;
    };

    ggml_tensor * view(ggml_context * ctx, int32_t il, int kind, bool all) const;

    const uint32_t ratio;
    const uint32_t state_size;
    const uint32_t n_embd_state;
    const uint32_t n_stream;
    const uint32_t n_rs_seq;

    llama_memory_bufs ctxs_bufs;

    std::vector<layer> layers;

    // model layer id -> index in layers
    std::unordered_map<int32_t, int32_t> map_layer_ids;
};

// A raw token cache plus K-only caches of compressed blocks: CSA, HCA and the keys of the lightning indexer.
// The compressed caches are storage only, llama_kv_cache_dsv4_context plans per ubatch which rows are written
// and visible. All of them have one stream per sequence, whatever `unified` says.
// Token positions are taken for row numbers, which does not hold for multi-modal input.

class llama_kv_cache_dsv4 : public llama_memory_i {
public:
    // the compressed caches and their compressor states are indexed by these
    enum comp_type { CSA, HCA, LID, N_COMP };

    llama_kv_cache_dsv4(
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
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    // the compressed rows have positions derived from their blocks, which a shift would not move
    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    // only whole sequences, or the last tokens of one while a rollback snapshot of the compressors covers them
    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override {
        kv_raw->seq_add(seq_id, p0, p1, shift);
    }
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override {
        kv_raw->seq_div(seq_id, p0, p1, d);
    }

    // The raw SWA cache can hold a wider window, but the compressed state cannot be rolled back inside it:
    // only the last position is reported, which makes the server restore checkpoints instead.
    llama_pos seq_pos_min(llama_seq_id seq_id) const override { return seq_pos_max(seq_id); }
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    llama_kv_cache_iswa * get_raw() const { return kv_raw.get(); }

    llama_kv_cache        * get_comp      (int type) const { return kv_comp[type].get(); }
    llama_dsv4_comp_state * get_comp_state(int type) const { return states[type].get(); }

    llama_kv_cache        * get_csa() const { return get_comp(CSA); }
    llama_kv_cache        * get_hca() const { return get_comp(HCA); }
    llama_kv_cache        * get_lid() const { return get_comp(LID); }
    llama_dsv4_comp_state * get_csa_state() const { return get_comp_state(CSA); }
    llama_dsv4_comp_state * get_hca_state() const { return get_comp_state(HCA); }
    llama_dsv4_comp_state * get_lid_state() const { return get_comp_state(LID); }

    // layer whose compressed-KV storage `il` reads, -1 = no compressed KV
    int32_t get_comp_read_layer(int32_t il) const { return comp_read[il]; }

    uint32_t get_n_rs_seq() const { return n_rs_seq; }

    // [n_seq_max] pending rollback of each sequence, in tokens
    const std::vector<uint32_t> & get_rs_idx() const { return rs_idx; }

    // the ubatches consume the pending rollbacks and leave snapshots for their own last tokens
    void update_rs_for_ubatches(const std::vector<llama_ubatch> & ubatches);

    // copy the sources into their mirrors after a state read
    void refill_comp_mirrors();

private:
    llama_hparams hparams_raw;
    std::array<llama_hparams, N_COMP> hparams_comp;

    const uint32_t n_seq_max;
    const uint32_t n_rs_seq;

    std::vector<uint32_t> rs_idx;

    // [n_seq_max] largest rollback that the snapshots written by the last ubatch of the sequence allow
    std::vector<uint32_t> rs_max;

    // [n_layer] storage layer -> layer whose rows it holds (itself, or the source of a mirror)
    std::vector<int32_t> comp_il_src;

    // [n_layer] see get_comp_read_layer(): the layer itself, its V4.1 kv source or a mirror of it
    std::vector<int32_t> comp_read;

    bool comp_mirrors_stale = false;

    std::unique_ptr<llama_kv_cache_iswa> kv_raw;

    std::array<std::unique_ptr<llama_kv_cache>,        N_COMP> kv_comp;
    std::array<std::unique_ptr<llama_dsv4_comp_state>, N_COMP> states;

    // seq_id < 0: all sequences
    void clear_compressed(llama_seq_id seq_id, bool data);
    void reset_rs(llama_seq_id seq_id);
};

// DSV4 attention only reads the SWA half of the raw cache, the base half has no DSV4 layers.
// A token that several sequences share is written once per sequence (ubatches_write) and read from the
// stream of the first one.
class llama_kv_cache_dsv4_raw_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    llama_kv_cache_dsv4_raw_context(llama_kv_cache_iswa * kv);

    llama_kv_cache_dsv4_raw_context(
            llama_kv_cache_iswa * kv,
            llama_context * lctx,
            bool optimize);

    llama_kv_cache_dsv4_raw_context(
            llama_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base_write,
            slot_info_vec_t sinfos_swa_write,
            slot_info_vec_t sinfos_swa_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_ubatch> ubatches_write);

    bool next() override;
    bool apply() override;

    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override { return ubatches[i_next]; }

    uint32_t get_n_kv()    const { return n_kv; }
    uint32_t get_n_write() const { return ubatches_write.empty() ? 0 : ubatches_write[i_next].n_tokens; }

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const { return kv_swa->get_k(ctx, il, n_kv, sinfos_read[i_next]); }
    // k_idxs [get_n_write()]
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    std::vector<ggml_tensor *> get_k_rot() const { return kv_swa->get_k_rot(); }

    void set_input_k_idxs(ggml_tensor * dst) const {
        kv_swa->set_input_k_idxs(dst, &ubatches_write[i_next], sinfos_write[i_next]);
    }
    void set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
        kv_swa->set_input_attn_mask(attn_mask, ubatch, causal_attn);
    }

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
        kv_swa->get_prev_tokens(ubatch, n, res);
    }

private:
    size_t i_next = 0;

    llama_kv_cache * kv_swa;

    slot_info_vec_t sinfos_write;
    slot_info_vec_t sinfos_read;
    std::vector<llama_ubatch> ubatches;
    std::vector<llama_ubatch> ubatches_write;

    // base: the batch or update context, swa: the update context only (apply() writes its batch cells)
    llama_memory_context_ptr ctx_base_mem;
    llama_memory_context_ptr ctx_swa_mem;

    uint32_t n_kv;

    llama_memory_status status = LLAMA_MEMORY_STATUS_SUCCESS;
};

// The rows of a compressed cache are graph outputs and not token writes: this exposes its K tensors
// without the cell bookkeeping of a llama_kv_cache_context.
class llama_kv_cache_dsv4_comp_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    llama_kv_cache_dsv4_comp_context(llama_kv_cache * kv);

    llama_kv_cache_dsv4_comp_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    bool next() { return n_ubatches == 0 || ++i_cur < n_ubatches; }

    uint32_t get_n_kv() const { return kv->get_size(); }

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const { return kv->get_k(ctx, il, get_n_kv(), sinfos[i_cur]); }
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
        return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
    }

    std::vector<ggml_tensor *> get_k_rot() const { return kv->get_k_rot(); }

private:
    llama_kv_cache * kv;

    size_t i_cur = 0;
    size_t n_ubatches = 0;

    // per ubatch: the streams to read
    slot_info_vec_t sinfos;
};

class llama_kv_cache_dsv4_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // What one ubatch does to a compressor: update its state, commit the blocks that the ubatch completes
    // to the compressed cache and mask the compressed attention.
    // State rows are indexed in the graph-local tensor [state with its snapshots | rows of the ubatch tokens],
    // the commits read [current state | rows of the ubatch tokens | one zero/-inf row].
    struct comp_plan {
        // [n_tokens] pos % ratio, the APE row of the token
        std::vector<int32_t> state_pos;

        // ubatch token -> row of the current state that keeps it; the destinations are unique
        std::vector<int32_t> state_persist_src_idxs;
        std::vector<int32_t> state_persist_dst_idxs;

        // snapshot rows -> current state, before the graph reads it (a pending rollback)
        std::vector<int32_t> state_restore_src_idxs;
        std::vector<int32_t> state_restore_dst_idxs;

        // rows after the ubatch -> snapshot rows
        std::vector<int32_t> state_snapshot_src_idxs;
        std::vector<int32_t> state_snapshot_dst_idxs;

        // [n_blocks*ratio] rows that each committed block compresses
        // with overlap: [2*n_blocks*ratio], the rows of the previous window of all blocks, then of the current one
        std::vector<int32_t> state_read_idxs;

        // [n_blocks] compressed cache row of each committed block and its RoPE position
        // a block that only pads the graph goes to the last row of the stream, which stays masked
        std::vector<int64_t> state_write_idxs;
        std::vector<int32_t> state_write_pos;

        // [n_tokens] number of compressed rows that the token sees
        std::vector<int32_t> n_visible;

        // number of streams of the attention graph of this ubatch
        int64_t n_stream = 1;

        // compressed rows in the graph, padded past n_visible so that it does not change with every block
        int64_t n_kv = 0;
    };

    llama_kv_cache_dsv4_context(llama_memory_status status);

    // full-cache context: the plans are worst cases, for reserving
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv);

    // update context
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            llama_context * lctx,
            bool optimize,
            stream_copy_info sc_info_csa,
            stream_copy_info sc_info_hca,
            stream_copy_info sc_info_lid);

    // batch processing context
    llama_kv_cache_dsv4_context(
            llama_kv_cache_dsv4 * kv,
            slot_info_vec_t sinfos_raw_base_write,
            slot_info_vec_t sinfos_raw_swa_write,
            slot_info_vec_t sinfos_raw_swa_read,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_ubatch> ubatches_raw);

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override { return ubatches[i_next]; }

    const llama_kv_cache_dsv4_raw_context * get_raw() const { return ctx_raw.get(); }

    // null in an update context
    const llama_kv_cache_dsv4_comp_context * get_csa() const { return get_comp(llama_kv_cache_dsv4::CSA); }
    const llama_kv_cache_dsv4_comp_context * get_hca() const { return get_comp(llama_kv_cache_dsv4::HCA); }
    const llama_kv_cache_dsv4_comp_context * get_lid() const { return get_comp(llama_kv_cache_dsv4::LID); }

    const llama_dsv4_comp_state * get_csa_state() const { return get_state(llama_kv_cache_dsv4::CSA); }
    const llama_dsv4_comp_state * get_hca_state() const { return get_state(llama_kv_cache_dsv4::HCA); }
    const llama_dsv4_comp_state * get_lid_state() const { return get_state(llama_kv_cache_dsv4::LID); }

    // plan of the current ubatch
    const comp_plan & get_csa_plan() const { return get_plan(llama_kv_cache_dsv4::CSA); }
    const comp_plan & get_hca_plan() const { return get_plan(llama_kv_cache_dsv4::HCA); }
    const comp_plan & get_lid_plan() const { return get_plan(llama_kv_cache_dsv4::LID); }

    // the same, or in a full-cache context the worst case for the given ubatch
    const comp_plan & get_csa_plan(const llama_ubatch & ubatch) const { return get_plan(llama_kv_cache_dsv4::CSA, ubatch); }
    const comp_plan & get_hca_plan(const llama_ubatch & ubatch) const { return get_plan(llama_kv_cache_dsv4::HCA, ubatch); }
    const comp_plan & get_lid_plan(const llama_ubatch & ubatch) const { return get_plan(llama_kv_cache_dsv4::LID, ubatch); }

    int32_t get_comp_read_layer(int32_t il) const { return kv->get_comp_read_layer(il); }

private:
    template <typename T> using per_comp = std::array<T, llama_kv_cache_dsv4::N_COMP>;

    const llama_kv_cache_dsv4_comp_context * get_comp (int type) const { return ctx_comp[type].get(); }
    const llama_dsv4_comp_state            * get_state(int type) const { return kv ? kv->get_comp_state(type) : nullptr; }

    const comp_plan & get_plan(int type) const;
    const comp_plan & get_plan(int type, const llama_ubatch & ubatch) const;

    llama_kv_cache_dsv4 * kv = nullptr;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    // per ubatch
    per_comp<std::vector<comp_plan>> plans;

    std::unique_ptr<llama_kv_cache_dsv4_raw_context> ctx_raw;

    // set in the full-cache and update contexts
    per_comp<llama_memory_context_ptr> ctx_mem;

    per_comp<std::unique_ptr<llama_kv_cache_dsv4_comp_context>> ctx_comp;

    per_comp<stream_copy_info> sc_info;

    bool reserve_plans = false;
    mutable per_comp<comp_plan> reserve_plan;

    llama_memory_status status;
};
