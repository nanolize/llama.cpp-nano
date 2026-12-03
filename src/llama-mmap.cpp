#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <cerrno>
#include <algorithm>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <malloc.h>
    #include <windows.h>
    #include <io.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

struct llama_file::impl {
#if defined(_WIN32)
    HANDLE fp_win32        = INVALID_HANDLE_VALUE;
    HANDLE fp_win32_direct = INVALID_HANDLE_VALUE;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        while (!ret.empty() && (ret.back() == '\r' || ret.back() == '\n')) {
            ret.pop_back();
        }

        return ret;
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) : fname(fname) {
        init_buffered_io(mode);
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            DWORD error = ERROR_SUCCESS;
            if (!init_direct_io(error)) {
                LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                               fname, GetErrorMessageWin32(error).c_str());
            }
        }
    }

    bool init_direct_io(DWORD& error) {
        error = ERROR_SUCCESS;
        alignment = 1;

        fp_win32_direct = ReOpenFile(
            fp_win32,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_NO_BUFFERING);

        if (fp_win32_direct == INVALID_HANDLE_VALUE) {
            error = GetLastError();
            return false;
        }

        const bool ok = [&]() -> bool {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
            FILE_STORAGE_INFO storage_info{};
            if (!GetFileInformationByHandleEx(
                    fp_win32_direct,
                    FileStorageInfo,
                    &storage_info,
                    static_cast<DWORD>(sizeof(storage_info)))) {
                error = GetLastError();
                return false;
            }

            alignment = std::max<size_t>({
                static_cast<size_t>(storage_info.LogicalBytesPerSector),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance),
                static_cast<size_t>(storage_info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity)
            });
#else
            error = ERROR_NOT_SUPPORTED;
            return false;
#endif
            if (alignment <= 1 || (alignment & (alignment - 1)) != 0) {
                error = ERROR_NOT_SUPPORTED;
                return false;
            }

            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(fp_win32_direct, zero, nullptr, FILE_BEGIN)) {
                error = GetLastError();
                return false;
            }

            return true;
        }();

        if (!ok) {
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            return false;
        }

        LLAMA_LOG_INFO("%s: file '%s' opened with unbuffered I/O (alignment: %zu bytes)\n",
                       __func__, fname.c_str(), alignment);
        return true;
    }

    void init_buffered_io(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("tell error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t read_offset = tell();
        if (read_offset > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (!has_direct_io()) {
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);
                DWORD chunk_read = 0;
                BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
                                       to_read, &chunk_read, NULL);
                if (!result) {
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
                }
                if (chunk_read < to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += chunk_read;
            }
            return;
        }

        DWORD error = ERROR_SUCCESS;
        if ((read_offset & (alignment - 1)) != 0 ||
            (len & (alignment - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) != 0) {
            error = ERROR_INVALID_PARAMETER;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = read_offset;
            if (!SetFilePointerEx(fp_win32_direct, li, NULL, FILE_BEGIN)) {
                error = GetLastError();
            }
        }

        size_t bytes_read = 0;
        const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);
        while (error == ERROR_SUCCESS && bytes_read < len) {
            const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
                                   to_read, &chunk_read, NULL);
            if (!result) {
                error = GetLastError();
                if (error == ERROR_HANDLE_EOF && bytes_read == size - read_offset) {
                    error = ERROR_SUCCESS;
                    break;
                }
                break;
            }

            bytes_read += chunk_read;
            if (chunk_read < to_read) {
                if (bytes_read == size - read_offset) {
                    break;
                }
                error = ERROR_HANDLE_EOF;
            }
        }

        if (error == ERROR_INVALID_PARAMETER || error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), GetErrorMessageWin32(error).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(read_offset, SEEK_SET);
            read_raw_unsafe(ptr, len);
            return;
        }
        if (error != ERROR_SUCCESS) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(error).c_str()));
        }

        seek(len > size - read_offset ? size : read_offset + len, SEEK_SET);
    }

    void read_aligned_chunk(void * dest, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        const size_t aligned_offset = offset & ~(alignment - 1);
        const size_t offset_from_alignment = offset - aligned_offset;
        const size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        struct aligned_buffer_deleter {
            void operator()(void * p) const { _aligned_free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(_aligned_malloc(buffer_size, alignment));
        if (!buffer) {
            LLAMA_LOG_WARN("%s: Falling back to buffered I/O due to %s\n",
                           __func__, GetErrorMessageWin32(ERROR_NOT_ENOUGH_MEMORY).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t chunk_skip = std::min(skip, n);
            const size_t count = std::min(n - chunk_skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + chunk_skip, count);

            copied += count;
            skip   -= chunk_skip;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, LLAMA_DIRECT_IO_BUFFER_SIZE);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fp_win32_direct != INVALID_HANDLE_VALUE && alignment > 1;
    }

    ~impl() {
        if (fp_win32_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(fp_win32_direct);
        }
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    std::string fname;
#else
    int fd = -1; // open while the file is read with direct I/O, and then fp is not
    std::string fname;

    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#ifdef __linux__
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            fd = open(fname, O_RDONLY | O_DIRECT);
            if (fd != -1) {
                struct stat st{};
                fstat(fd, &st);
                size      = st.st_size;
                alignment = st.st_blksize;
                seek(0, SEEK_SET);
                LLAMA_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
#endif
        open_buffered(mode);
    }

    impl(FILE * file) : fname("(file*)"), fp(file), owns_fp(false) {
        measure();
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }

    void open_buffered(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (!fp) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        measure();
    }

    void measure() {
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    // gives up direct I/O and continues with a buffered stream at the same offset
    void use_buffered_io(const char * caller, int error) {
        LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n", caller, fname.c_str(), strerror(error));
        const size_t offset = tell();
        close(fd);
        fd = -1;
        alignment = 1;
        open_buffered("rb");
        seek(offset, SEEK_SET);
    }

    size_t tell() const {
        const off_t pos = fd == -1 ? ftello(fp) : lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format(fd == -1 ? "ftell error: %s" : "lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        if ((fd == -1 ? fseeko(fp, offset, whence) : lseek(fd, offset, whence)) == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            // a read that runs past the end of the file stops there
            len = std::min(len, size - tell());
            const size_t n_read = std::fread(ptr, len, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (len > 0 && n_read != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
            return;
        }

        char * dst = static_cast<char *>(ptr);
        while (len > 0) {
            const ssize_t n_read = ::read(fd, dst, len);
            if (n_read > 0) {
                dst += n_read;
                len -= n_read;
            } else if (n_read == 0) {
                // an aligned read ends in the last block of the file: what lies beyond its end reads as zeros
                if ((size_t) lseek(fd, 0, SEEK_CUR) != size) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }
                std::memset(dst, 0, len);
                return;
            } else if (errno == EFAULT || errno == EINVAL || errno == EIO) {
                use_buffered_io(__func__, errno);
                read_raw_unsafe(dst, len);
                return;
            } else if (errno != EINTR) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
        }
    }

    // reads len bytes at any offset through an aligned buffer of at most LLAMA_DIRECT_IO_BUFFER_SIZE bytes
    void read_aligned_chunk(void * dest, size_t len) {
        const size_t offset = tell();
        size_t       skip   = offset & (alignment - 1);
        const size_t n_read = (skip + len + alignment - 1) & ~(alignment - 1);
        const size_t n_buf  = std::min<size_t>(n_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        void * aligned = nullptr;
        if (const int error = posix_memalign(&aligned, alignment, n_buf)) {
            use_buffered_io(__func__, error);
            read_raw_unsafe(dest, len);
            return;
        }
        const std::unique_ptr<void, void (*)(void *)> buf(aligned, free);

        seek(offset - skip, SEEK_SET);

        char * dst    = static_cast<char *>(dest);
        size_t n_left = len;
        for (size_t done = 0; done < n_read; ) {
            const size_t n = std::min(n_buf, n_read - done);
            read_raw_unsafe(buf.get(), n);

            const size_t n_copy = std::min(n - skip, n_left);
            memcpy(dst, static_cast<char *>(buf.get()) + skip, n_copy);

            dst    += n_copy;
            n_left -= n_copy;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (std::fwrite(ptr, len, 1, fp) != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }
#endif

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }

void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }
void llama_file::read_aligned_chunk(void * dest, size_t size) { pimpl->read_aligned_chunk(dest, size); }
uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

#if defined(_POSIX_MAPPED_FILES) || defined(_WIN32)
// the parts of [0, limit) that no range covers
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    std::sort(ranges.begin(), ranges.end());

    llama_mmap::ranges gaps;
    size_t covered = 0;
    for (const auto & [first, last] : ranges) {
        if (first >= limit) {
            break;
        }
        if (first > covered) {
            gaps.emplace_back(covered, first);
        }
        covered = std::max(covered, std::min(last, limit));
    }
    if (covered < limit) {
        gaps.emplace_back(covered, limit);
    }
    return gaps;
}
#endif

struct llama_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    llama_mmap::ranges mapped; // what unmap_fragment() has left of the mapping

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        size = file->size();
        const int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) {
            prefetch = 0;
        }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // populating the mapping would read the lazy ranges as well
        if (prefetch && lazy_ranges.empty()) {
            flags |= MAP_POPULATE;
        }
#endif
        addr = mmap(NULL, size, PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        const size_t page_mask = ~((size_t) sysconf(_SC_PAGESIZE) - 1);
        // advises the pages that [first, last) touches
        auto advise = [&](size_t first, size_t last, int advice, const char * advice_name) {
            first &= page_mask;
            last   = std::min((last + ~page_mask) & page_mask, size);
            if (first < last && posix_madvise((char *) addr + first, last - first, advice)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", advice_name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & [first, last] : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                advise(first, last, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        for (const auto & [first, last] : lazy_ranges) {
            advise(first, last, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }
        if (numa) {
            advise(0, size, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }

        mapped.emplace_back(0, size);
    }

    void unmap_fragment(size_t first, size_t last) {
        const size_t page_size = sysconf(_SC_PAGESIZE);
        first = (first + page_size - 1) & ~(page_size - 1);
        last  = last & ~(page_size - 1);
        if (last <= first) {
            return;
        }

        if (munmap((char *) addr + first, last - first)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        llama_mmap::ranges kept;
        for (const auto & [beg, end] : mapped) {
            if (beg < std::min(end, first)) {
                kept.emplace_back(beg, std::min(end, first));
            }
            if (std::max(beg, last) < end) {
                kept.emplace_back(std::max(beg, last), end);
            }
        }
        mapped = std::move(kept);
    }

    ~impl() {
        for (const auto & [beg, end] : mapped) {
            if (munmap((char *) addr + beg, end - beg)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges) : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * ptr, size_t len) const {
        if (mlock(ptr, len) == 0) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        const char * reason = std::strerror(errno);
        // the suggestion only helps where the limit is what stopped the lock and can still be raised
        bool suggest = errno == ENOMEM;
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        suggest = false;
#else
        struct rlimit limit;
        if (suggest && (getrlimit(RLIMIT_MEMLOCK, &limit) || (uint64_t) limit.rlim_max > (uint64_t) limit.rlim_cur + len)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                len, size, reason, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        const size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size <= size) {
            return;
        }
        if (raw_lock((uint8_t *) addr + size, target_size - size)) {
            size = target_size;
        } else {
            failed_already = true;
        }
    }

    void * addr = NULL;
    size_t size = 0; // bytes locked so far

    bool failed_already = false;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

void llama_prefetch(llama_memory_ranges mr) {
#if defined(__linux__) || defined(__APPLE__) || (defined(_WIN32) && _WIN32_WINNT >= 0x602)
    if (mr.empty()) {
        return;
    }

#if defined(_WIN32)
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
#else
    static const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) {
        return;
    }

    // mr becomes its page-aligned ranges in address order, with those that overlap or touch joined
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });
    const uintptr_t page = page_size;
    size_t n_merged = 0;
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t first = (uintptr_t) range.addr / page * page;
        const uintptr_t last  = ((uintptr_t) range.addr + range.size + page - 1) / page * page;

        llama_memory_range * prev = n_merged > 0 ? &mr[n_merged - 1] : nullptr;
        if (prev && first <= (uintptr_t) prev->addr + prev->size) {
            prev->size = std::max<size_t>(prev->size, last - (uintptr_t) prev->addr);
        } else {
            mr[n_merged++] = { (const void *) first, last - first };
        }
    }
    mr.resize(n_merged);
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(mr.size());
    for (const auto & range : mr) {
        entries.push_back({ const_cast<PVOID>(range.addr), (SIZE_T) range.size });
    }
    if (!entries.empty() && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
        LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                llama_format_win_err(GetLastError()).c_str());
    }
#else
    for (const auto & range : mr) {
        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return;
        }
    }
#endif
#else
    GGML_UNUSED(mr);
#endif
}
