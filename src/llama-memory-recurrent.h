#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include "ggml-cpp.h"

#include <map>
#include <set>
#include <vector>

struct llama_hparams;
struct llama_model;

// Allocates the tensors of ctx on buft, or throws. With no_alloc they get an empty buffer instead, which keeps
// the scheduler from allocating them: their memory use is then ggml_backend_alloc_ctx_tensors_from_buft_size().
ggml_backend_buffer_ptr llama_memory_alloc_ctx(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

// One cell holds the whole state of a sequence. cells[seq_id].tail is the cell of sequence seq_id.
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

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

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // Splits the batch by sequence if embd_all, else in equal parts that keep the last 1 + n_rs_seq tokens of a
    // sequence in one ubatch, so its rollback snapshots stay valid. False if tokens are left over.
    bool split_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all, bool sequential,
            std::vector<llama_ubatch> & ubatches) const;

    // dry run of find_slot over the ubatches; cells, head and used are restored
    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // places the sequences of the ubatch in the contiguous cells [head, head + n)
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // first cell of the last slot
    uint32_t size = 0; // cells, shared by all sequences
    uint32_t used = 0; // cells with a sequence

    // rollback snapshots per sequence: without rs_replay the tensors hold 1 + n_rs_seq planes of size rows
    uint32_t n_rs_seq = 0;

    // per sequence, the plane the next ubatch reads its state from; reset by s_copy()
    std::vector<uint32_t> rs_idx;

    // one plane plus the inputs of the last ubatch, of which the next ubatch replays the accepted part
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    uint32_t n = 0; // cells of the last slot

    int32_t rs_z = -1; // first cell of the last slot that no cell copies from, read as the zero state

    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // cell the state is copied from
        int32_t   src0 = -1; // src as it was when the slot was found, read when the inputs are set
        int32_t   tail = -1;

        // largest rollback the last ubatch allows: n <= n_rs_seq + 1 tokens leave the snapshots 0..n-1
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and how many of them the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer, nullptr for a layer the filter left out
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    std::vector<ggml_tensor *> p_l; // PLE conv history
    // rs_replay: pending k, v, and gates then betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    const bool no_alloc;

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // the filter left no layer
    bool is_empty() const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    // zeroes what a failed state_read_data() may have written to the cells [cell_head, cell_head + cell_count)
    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    llama_memory_recurrent_context(llama_memory_status status);

    // full cache
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override { return ubatches[i_next]; }

    // the cells of the slot, or all cells of a full cache
    uint32_t get_n_rs() const { return is_full ? mem->size : mem->n; }
    uint32_t get_head() const { return is_full ? 0 : mem->head; }
    int32_t  get_rs_z() const { return is_full ? 0 : mem->rs_z; }
    uint32_t get_size() const { return mem->size; }
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const    { return mem->r_l[il]; }
    ggml_tensor * get_s_l(int32_t il) const    { return mem->s_l[il]; }
    ggml_tensor * get_p_l(int32_t il) const    { return mem->p_l[il]; }
    ggml_tensor * get_spk_l (int32_t il) const { return mem->spk_l[il]; }
    ggml_tensor * get_spv_l (int32_t il) const { return mem->spv_l[il]; }
    ggml_tensor * get_spgb_l(int32_t il) const { return mem->spgb_l[il]; }

    // row of the state that cell head + i reads; resets the rollback index of its sequence
    int32_t s_copy(int i) const;

    bool     get_rs_replay() const { return mem->rs_replay; }
    // rollback through snapshot planes, so the states are never in place
    bool     get_rs_snapshots() const { return mem->n_rs_seq != 0 && !mem->rs_replay; }
    uint32_t get_rs_rep(int i) const { return is_full ? 0 : mem->cells[i + mem->head].rs_rep; }

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem = nullptr;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const bool is_full = false;
};
