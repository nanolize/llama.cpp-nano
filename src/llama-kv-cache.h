#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

class llama_kv_cache : public llama_memory_i {
public:
    // whole-stream buffer copies queued by seq_cp(), done by the next update
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // where a ubatch goes: token i of stream strm[s] is stored in cell idxs[s][i]
    struct slot_info {
        using idx_vec_t = std::vector<uint32_t>;

        // range of the streams used
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        // cells per stream
        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // single stream whose cells are head(), head() + 1, ...
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            for (size_t i = 1; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != idxs[0][0] + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other, // a llama_kv_cache whose cells (and, through share, layers) this one uses
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
                 const char *   name_tag = "",    // keeps the tensor names of several caches of one model apart
                       bool   is_indexer = false); // the keys are rotated with the indexer RoPE parameters

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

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

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache
    //

    uint32_t get_size()      const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream()  const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // model layer ids of the cache layers
    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read() that reports or is given the cells of the restored tokens, for a cache that mirrors another one
    //   sinfos_out: receives the layout used, one entry per stream, empty for a stream without cells
    //   sinfos_in : the layout to use instead of a search, one entry per stream with as many cells as the state holds
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // takes back a state_read() of seq_id (-1: the whole cache) that another memory could not complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph building
    //

    // number of cells to attend, padded so that graphs can be reused
    uint32_t get_n_kv(const slot_info & sinfo) const;

    // Number of token groups of the ubatch with one sequence each, which attend only the cells of their sequence
    // (see ggml_flash_attn_ext_rows); 1 when the ubatch does not split that way.
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices, 0 with several streams (no kv_rows)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // nullptr unless the cache type needs a scale
    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // k_cur, v_cur: [n_embd_head, n_head, n_tokens] with contiguous heads
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation
    //

    // slots for all the ubatches in turn, empty if one does not fit; the cells are left as they were
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // cont: the cells have to be consecutive. Empty result on failure.
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // graph inputs
    //

    // I64 [n_tokens]; the V indices of a transposed cache are [n_tokens*n_embd_v_gqa_max], one per element
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    // per model layer, nullptr without rotation
    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // Pools of kpool consecutive tokens of a sequence in position order, rebuilt from the cells (pooled indexer, hy_v4_flash).
    //   pool_idxs [kpool, n_pool]          I32: cells of each complete pool, cell 0 for an unused pool
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member
    //   pool_mask [n_pool, n_tokens]       F16: 0 for the pools of the token's sequence before the token's own, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool up to the token, then the token's cell
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;

    // dst I32 [n_kv, n_tokens]: token pos - cell pos if in [0, extent), else extent
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // whether llama_kv_cell_ext is part of the saved state
    bool has_cell_ext() const;

    // res [n, n_tokens]: the n tokens before each token of the ubatch in its sequence, LLAMA_TOKEN_NULL where there is
    // none. Call after apply_ubatch(). Tokens of an embedding or mixed ubatch are ordered as in the ubatch, not by position.
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        uint32_t il; // model layer

        ggml_tensor * k;
        ggml_tensor * v; // nullptr with MLA

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        // 2D views of one stream
        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    // [from, to) cell ranges
    using cell_ranges_t = std::vector<std::pair<uint32_t, uint32_t>>;

    bool v_trans = true;

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // size of the Hadamard rotation of the cached heads, 0 for none
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // head size of all cache layers, -1 if they differ
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    llama_memory_bufs attn_rot_bufs;

    int debug = 0; // env LLAMA_KV_CACHE_DEBUG

    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE; // of this cache, not of the model

    llama_memory_bufs ctxs_bufs;

    // where find_slot() starts its search in each stream
    std::vector<uint32_t> v_heads;

    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl; // of `other` when there is one

    llama_kv_cells_vec & v_cells;

    std::vector<uint32_t> seq_to_stream;

    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer -> index in layers
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    void init_rotation(const char * name_tag);

    // lowers the search head of a stream to a cell that became free
    void head_lower(uint32_t strm, uint32_t freed);

    // cells of the sequence at positions [p0, p1) after the defaults of the seq_* calls
    std::vector<uint32_t> seq_cells(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    // Visits the data of cell ranges of a stream in the order of the state format: the K rows of every layer, then
    // the V rows (transposed: the V elements, row by row) of every layer.
    //   header(tensor, is_k, il, n_embd) once per tensor, false stops the visit and is returned
    //   data(tensor, offset, size)
    template <typename H, typename D>
    bool visit_cell_data(uint32_t strm, const cell_ranges_t & ranges, H && header, D && data) const;

    void state_write_meta(llama_io_write_i & io, uint32_t strm, const cell_ranges_t & ranges, llama_seq_id seq_id) const;
    void state_write_data(llama_io_write_i & io, uint32_t strm, const cell_ranges_t & ranges) const;

    // sinfo_in: cells to use instead of searching
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    // also zeroes the data of the cells of sinfo
    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // a failure
    llama_kv_cache_context(llama_memory_status status);

    // the full cache
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // a pending update
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    uint32_t get_n_kv()      const { return n_kv; }
    uint32_t get_n_kv_rows() const { return n_kv_rows; }

    // the rest forwards to the cache with the slot of the current ubatch

    ggml_type type_k() const { return kv->type_k(); }
    ggml_type type_v() const { return kv->type_v(); }

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const { return kv->get_k(ctx, il, n_kv, sinfos[i_cur]); }
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const { return kv->get_v(ctx, il, n_kv, sinfos[i_cur]); }

    ggml_tensor * get_k_scale(int32_t il) const { return kv->get_k_scale(il); }
    ggml_tensor * get_v_scale(int32_t il) const { return kv->get_v_scale(il); }

    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
        return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
    }
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
        return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
    }

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const { return kv->build_input_k_idxs(ctx, ubatch); }
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const { return kv->build_input_v_idxs(ctx, ubatch); }

    std::vector<ggml_tensor *> get_k_rot() const { return kv->get_k_rot(); }
    std::vector<ggml_tensor *> get_v_rot() const { return kv->get_v_rot(); }

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const { kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]); }
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const { kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]); }

    void set_input_k_shift(ggml_tensor * dst) const { kv->set_input_k_shift(dst); }

    void set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
        kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
    }
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const { kv->set_input_pos_bucket(dst, ubatch); }
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const {
        kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
    }
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
        kv->set_input_relative_pos(dst, ubatch, extent);
    }

    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
        kv->get_prev_tokens(ubatch, n, res);
    }

private:
    llama_memory_status status;

    llama_kv_cache * kv   = nullptr;
    llama_context  * lctx = nullptr;

    // update
    bool do_shift = false;

    stream_copy_info sc_info;

    // batch
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    // of the current ubatch, see llama_kv_cache::get_n_kv() and get_n_kv_rows()
    int32_t  n_kv      = 0;
    uint32_t n_kv_rows = 0;
};
