#pragma once

#include "llama.h"
#include "ggml-cpp.h"
#include "llama-graph.h"

#include <functional>
#include <map>
#include <memory>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    ggml_type type_k;
    ggml_type type_v;

    bool swa_full; // the SWA cache is as large as the base cache

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    bool no_alloc; // measure the allocations without making them
};

// Tensor contexts of a memory with their backend buffers.
// With no_alloc the buffers are empty placeholders, and memory_breakdown() reports what would be allocated.
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocates (or simulates) the tensors of ctx on buft, zeroes the buffer and keeps both
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // one buffer for a caller that keeps its contexts itself; throws when the allocation fails
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// the first failure, else SUCCESS if either has an update, else NO_UPDATE
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

bool llama_memory_status_is_fail(llama_memory_status status);

// The ubatches of one batch (or one pending update) and what the memory needs to process them.
// Only apply() changes the memory.
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // moves to the next ubatch, false after the last one
    virtual bool next() = 0;

    // stores the current ubatch in the memory, false on failure
    virtual bool apply() = 0;

    virtual const llama_ubatch & get_ubatch() const = 0;

    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

struct llama_memory_i {
    // false: the layer gets no cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // the layer whose memory layer il uses, negative for its own
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // Splits the batch into ubatches and checks that they fit; get_status() of the result tells.
    // embd_all: all tokens of a sequence stay in one ubatch
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // a full memory, for reserving worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // pending shifts and copies; status NO_UPDATE when there are none
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    virtual bool get_can_shift() const = 0;

    // data: also zero the buffers
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
