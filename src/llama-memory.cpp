#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <set>
#include <stdexcept>
#include <string>

bool llama_memory_status_is_fail(llama_memory_status status) {
    return status == LLAMA_MEMORY_STATUS_FAILED_PREPARE || status == LLAMA_MEMORY_STATUS_FAILED_COMPUTE;
}

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    for (const auto s : { s0, s1 }) {
        if (llama_memory_status_is_fail(s)) {
            return s;
        }
    }

    return s0 == LLAMA_MEMORY_STATUS_SUCCESS || s1 == LLAMA_MEMORY_STATUS_SUCCESS
        ? LLAMA_MEMORY_STATUS_SUCCESS
        : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf(no_alloc
            ? ggml_backend_buft_alloc_buffer(buft, 0)
            : ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));

    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }

    if (no_alloc) {
        // a tensor with a buffer is left alone by the backend scheduler
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get();
        }
    }

    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    auto buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // the padding must not hold NaNs
    ggml_backend_buffer_clear(buf.get(), 0);

    return bufs.emplace_back(std::move(ctx), std::move(buf)).second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    for (const auto & [ctx, buf] : bufs) {
        auto * buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
        }

        res[buft] += no_alloc
            ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft)
            : ggml_backend_buffer_get_size(buf.get());
    }

    return res;
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    // records the tensors of a state write and drops the data
    struct : llama_io_write_i {
        std::set<ggml_tensor *> tensors;
        size_t size = 0;

        void write(const void *, size_t n) override {
            size += n;
        }

        void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
            tensors.insert(tensor);
            size += n;
        }

        size_t n_bytes() override {
            return size;
        }
    } io;

    if (mem) {
        mem->state_write(io);
    }

    return { io.tensors.begin(), io.tensors.end() };
}

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> res;

    for (const auto * t : llama_memory_get_tensors(mem)) {
        res.insert(t->buffer);
    }

    return { res.begin(), res.end() };
}
