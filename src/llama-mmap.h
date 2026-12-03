#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// size of the staging buffer of direct I/O reads
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    // direct I/O is only tried for mode "rb" and falls back to buffered I/O when it cannot be used
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file); // not closed by the destructor
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const;

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    // with direct I/O: offset, len and ptr have to be multiples of read_alignment()
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // [first, last) byte ranges of a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    // prefetch: number of leading bytes to read ahead; lazy_ranges are left out of it
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    // unmaps the whole pages inside [first, last)
    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    // locks the first target_size bytes after ptr; after a failure nothing more is locked
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// asks the system to read ahead the host pages that cover these ranges
void llama_prefetch(llama_memory_ranges mr);
