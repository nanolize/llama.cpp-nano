#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

struct llama_model_loader {
    struct llama_tensor_weight {
        uint16_t idx;  // index into files
        size_t   offs; // absolute offset of the data in that file

        ggml_tensor * tensor;

        // throws when the tensor is not in gguf_ctx or its data ends past the end of the file
        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor);
    };

    // orders by the layer number of "blk.N." names first, so weights iterate layer by layer
    struct weight_name_comparer {
        static int layer(const std::string & name) {
            int il = -1;
            sscanf(name.c_str(), "blk.%d.", &il);
            return il;
        }

        bool operator()(const std::string & a, const std::string & b) const {
            const int la = layer(a);
            const int lb = layer(b);
            return la != lb ? la < lb : a < b;
        }
    };

    static constexpr int TENSOR_NOT_REQUIRED    = 1 << 0;
    static constexpr int TENSOR_DUPLICATED      = 1 << 1;
    static constexpr int TENSOR_SKIP            = 1 << 2;
    static constexpr int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static constexpr int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static constexpr int TENSOR_READ_LAZY       = 1 << 5; // rows are read on demand from the mapping
    static constexpr int TENSOR_NO_SCALE        = 1 << 6; // the weight takes no dequantization scale

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum llama_lazy_mode mode = LLAMA_LAZY_MODE_OFF;

        // whether t is read lazily; a non-null w also records its byte range
        bool add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w);

        bool any() const {
            return !ranges.empty();
        }

        bool has(const ggml_tensor * t) const {
            return tensors.count(ggml_get_name(t)) > 0;
        }

        const llama_mmap::ranges & for_file(uint32_t idx) const {
            static const llama_mmap::ranges none;

            const auto it = ranges.find(idx);
            return it == ranges.end() ? none : it->second;
        }

        // lazy tensors always stay on the host: the default buffer type of the CPU device
        static ggml_backend_buffer_type_t buft();

    private:
        std::map<uint32_t, llama_mmap::ranges> ranges;
        std::set<std::string>                  tensors;
    } lazy;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // metadata_ptr.get(), or the caller's context when there is no file
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            return lhs.lazy != rhs.lazy ? lhs.lazy < rhs.lazy : ggml_backend_buft_comparator()(lhs.buft, rhs.buft);
        }
    };

    // the contexts of the created tensors, one for each buffer type, with lazy tensors apart
    std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;

    // by name of a matmul weight: where it was placed, so that its scale follows it
    std::unordered_map<std::string, ggml_backend_buffer_type_t> matmul_weight_bufts;

    // tensors that could not use the first buffer type of their list
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    // reads fname (with its splits), else file, else takes the caller's metadata for a model of user tensors
    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // only needed when the splits do not follow the naming scheme
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    static constexpr gguf_type kv_type() {
        if constexpr (std::is_same<T, bool>::value) {
            return GGUF_TYPE_BOOL;
        } else if constexpr (std::is_same<T, std::string>::value) {
            return GGUF_TYPE_STRING;
        } else if constexpr (std::is_floating_point<T>::value) {
            return sizeof(T) == 4 ? GGUF_TYPE_FLOAT32 : GGUF_TYPE_FLOAT64;
        } else {
            const bool s = std::is_signed<T>::value;
            switch (sizeof(T)) {
                case 1:  return s ? GGUF_TYPE_INT8  : GGUF_TYPE_UINT8;
                case 2:  return s ? GGUF_TYPE_INT16 : GGUF_TYPE_UINT16;
                case 4:  return s ? GGUF_TYPE_INT32 : GGUF_TYPE_UINT32;
                default: return s ? GGUF_TYPE_INT64 : GGUF_TYPE_UINT64;
            }
        }
    }

    // index of the key, or -1 when it is absent and not required
    int find_kv(const std::string & key, bool required) const;

    // same, and throws when the value is not of this type
    int find_kv(const std::string & key, gguf_type type, bool required) const;

    // the override given for the key, when its tag fits a value of this type
    const llama_model_kv_override * find_override(const std::string & key, gguf_type type) const;

    struct arr_info {
        int          kid; // -1: no array under the key
        gguf_type    type;
        size_t       n;
        const void * data; // null for strings
    };

    // elem is kv_type() of the elements to read into; a bool array reads as 32-bit integers when allow_bool
    arr_info find_arr(const std::string & key, gguf_type elem, bool allow_bool, bool required) const;

    template<typename T>
    void copy_arr(const arr_info & arr, T * dst) const {
        if constexpr (std::is_same<T, std::string>::value) {
            for (size_t i = 0; i < arr.n; i++) {
                dst[i] = gguf_get_arr_str(metadata, arr.kid, i);
            }
        } else if (arr.type == GGUF_TYPE_BOOL) {
            const int8_t * src = (const int8_t *) arr.data;
            std::transform(src, src + arr.n, dst, [](int8_t x) { return (T) (x != 0); });
        } else {
            std::copy_n((const T *) arr.data, arr.n, dst);
        }
    }

    template<typename T>
    bool get_arr_n(const std::string & key, T & result, bool required = true) {
        const int kid = find_kv(key, GGUF_TYPE_ARRAY, required);
        if (kid < 0) {
            return false;
        }
        result = gguf_get_arr_n(metadata, kid);
        return true;
    }

    template<typename T>
    bool get_arr_n(enum llm_kv kid, T & result, bool required = true) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true) {
        const arr_info arr = find_arr(key, kv_type<T>(), false, required);
        if (arr.kid < 0) {
            return false;
        }
        result.resize(arr.n);
        copy_arr(arr, result.data());
        return true;
    }

    // elements past the length of the stored array are left as they are
    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true) {
        const arr_info arr = find_arr(key, kv_type<T>(), true, required);
        if (arr.kid < 0) {
            return false;
        }
        if (arr.n > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr.n, key.c_str(), (uint32_t) N_MAX));
        }
        copy_arr(arr, result.data());
        return true;
    }

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true) {
        return get_arr(llm_kv(kid), result, required);
    }

    // a kv override of a fitting type wins over the file, also when the file has no such key
    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true) {
        if (const llama_model_kv_override * ovrd = find_override(key, kv_type<T>())) {
            if constexpr (std::is_same<T, bool>::value) {
                result = ovrd->val_bool;
            } else if constexpr (std::is_integral<T>::value) {
                result = ovrd->val_i64;
            } else if constexpr (std::is_floating_point<T>::value) {
                result = ovrd->val_f64;
            } else {
                result = ovrd->val_str;
            }
            return true;
        }

        const int kid = find_kv(key, kv_type<T>(), required);
        if (kid < 0) {
            return false;
        }
        if constexpr (std::is_same<T, std::string>::value) {
            result = gguf_get_val_str(metadata, kid);
        } else {
            memcpy(&result, gguf_get_val_data(metadata, kid), sizeof(T));
        }
        return true;
    }

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true) {
        if constexpr (std::is_same<T, enum llama_pooling_type>::value) {
            uint32_t value;
            const bool found = get_key(llm_kv(kid), value, required);
            result = found ? (enum llama_pooling_type) value : LLAMA_POOLING_TYPE_UNSPECIFIED;
            return found;
        } else {
            return get_key(llm_kv(kid), result, required);
        }
    }

    // an array of exactly n elements, or one value that is repeated n times
    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true) {
        const int kid = find_kv(key, required);
        if (kid < 0) {
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            const size_t n_arr = gguf_get_arr_n(metadata, kid);
            if (n != n_arr) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) n_arr));
            }
            return get_arr(key, result, required);
        }

        T value;
        if (!get_key(key, value, required)) {
            return false;
        }
        std::fill_n(result.begin(), n, value);
        return true;
    }

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    // a scalar only: an array under the key is an error when required, else it counts as absent
    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    // allow_reshape compares the number of elements only
    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    // null for a tensor that is absent and not required, or that the architecture does not use
    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    void done_getting_tensors(bool partial = false) const;

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr);

    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, disjoint byte ranges of file idx that hold the tensors of ctx, without the bytes of
    // tensors that only other contexts hold: a buffer wrapping the ranges must not pin those
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, ggml_context * ctx) const;

    void unmap_weight(const llama_tensor_weight & w) const;

    // with mmap returns a pointer into the mapping, else reads into buf and returns buf
    const void * load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // returns false when progress_callback cancelled the load
    bool load_all_data(
            struct ggml_context * ctx,
            std::vector<ggml_backend_buffer_t> & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
