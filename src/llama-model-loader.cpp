#include "llama-model-loader.h"

#include <future>
#include <mutex>
#include <regex>
#include <unordered_set>

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }
    return "unknown";
}

// every name carries the prefix, so that both forms are string literals
#define GUESSED "(guessed) "

static const std::pair<llama_ftype, const char *> FTYPE_NAMES[] = {
    { LLAMA_FTYPE_ALL_F32,          GUESSED "all F32" },
    { LLAMA_FTYPE_MOSTLY_F16,       GUESSED "F16" },
    { LLAMA_FTYPE_MOSTLY_BF16,      GUESSED "BF16" },
    { LLAMA_FTYPE_MOSTLY_Q1_0,      GUESSED "Q1_0" },
    { LLAMA_FTYPE_MOSTLY_Q2_0,      GUESSED "Q2_0" },
    { LLAMA_FTYPE_MOSTLY_F8_E4M3,   GUESSED "F8_E4M3" },
    { LLAMA_FTYPE_MOSTLY_Q4_0,      GUESSED "Q4_0" },
    { LLAMA_FTYPE_MOSTLY_Q4_1,      GUESSED "Q4_1" },
    { LLAMA_FTYPE_MOSTLY_Q5_0,      GUESSED "Q5_0" },
    { LLAMA_FTYPE_MOSTLY_Q5_1,      GUESSED "Q5_1" },
    { LLAMA_FTYPE_MOSTLY_Q8_0,      GUESSED "Q8_0" },
    { LLAMA_FTYPE_MOSTLY_MXFP4_MOE, GUESSED "MXFP4 MoE" },
    { LLAMA_FTYPE_MOSTLY_NVFP4,     GUESSED "NVFP4" },
    { LLAMA_FTYPE_MOSTLY_Q2_K,      GUESSED "Q2_K - Medium" },
    { LLAMA_FTYPE_MOSTLY_Q2_K_S,    GUESSED "Q2_K - Small" },
    { LLAMA_FTYPE_MOSTLY_Q3_K_S,    GUESSED "Q3_K - Small" },
    { LLAMA_FTYPE_MOSTLY_Q3_K_M,    GUESSED "Q3_K - Medium" },
    { LLAMA_FTYPE_MOSTLY_Q3_K_L,    GUESSED "Q3_K - Large" },
    { LLAMA_FTYPE_MOSTLY_Q4_K_S,    GUESSED "Q4_K - Small" },
    { LLAMA_FTYPE_MOSTLY_Q4_K_M,    GUESSED "Q4_K - Medium" },
    { LLAMA_FTYPE_MOSTLY_Q5_K_S,    GUESSED "Q5_K - Small" },
    { LLAMA_FTYPE_MOSTLY_Q5_K_M,    GUESSED "Q5_K - Medium" },
    { LLAMA_FTYPE_MOSTLY_Q6_K,      GUESSED "Q6_K" },
    { LLAMA_FTYPE_MOSTLY_TQ1_0,     GUESSED "TQ1_0 - 1.69 bpw ternary" },
    { LLAMA_FTYPE_MOSTLY_TQ2_0,     GUESSED "TQ2_0 - 2.06 bpw ternary" },
    { LLAMA_FTYPE_MOSTLY_IQ2_XXS,   GUESSED "IQ2_XXS - 2.0625 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ2_XS,    GUESSED "IQ2_XS - 2.3125 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ2_S,     GUESSED "IQ2_S - 2.5 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ2_M,     GUESSED "IQ2_M - 2.7 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ3_XS,    GUESSED "IQ3_XS - 3.3 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ3_XXS,   GUESSED "IQ3_XXS - 3.0625 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ1_S,     GUESSED "IQ1_S - 1.5625 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ1_M,     GUESSED "IQ1_M - 1.75 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ4_NL,    GUESSED "IQ4_NL - 4.5 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ4_XS,    GUESSED "IQ4_XS - 4.25 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ3_S,     GUESSED "IQ3_S - 3.4375 bpw" },
    { LLAMA_FTYPE_MOSTLY_IQ3_M,     GUESSED "IQ3_S mix - 3.66 bpw" },
};

const char * llama_ftype_name(llama_ftype ftype) {
    const char * name = GUESSED "unknown, may not work";
    for (const auto & entry : FTYPE_NAMES) {
        if (entry.first == (ftype & ~LLAMA_FTYPE_GUESSED)) {
            name = entry.second;
            break;
        }
    }
    return ftype & LLAMA_FTYPE_GUESSED ? name : name + strlen(GUESSED);
}

#undef GUESSED

// the file type a model has when most of its tensors are of this type
static const std::pair<ggml_type, llama_ftype> FTYPE_OF_TYPE[] = {
    { GGML_TYPE_F32,     LLAMA_FTYPE_ALL_F32 },
    { GGML_TYPE_F16,     LLAMA_FTYPE_MOSTLY_F16 },
    { GGML_TYPE_BF16,    LLAMA_FTYPE_MOSTLY_BF16 },
    { GGML_TYPE_Q4_0,    LLAMA_FTYPE_MOSTLY_Q4_0 },
    { GGML_TYPE_Q4_1,    LLAMA_FTYPE_MOSTLY_Q4_1 },
    { GGML_TYPE_Q5_0,    LLAMA_FTYPE_MOSTLY_Q5_0 },
    { GGML_TYPE_Q5_1,    LLAMA_FTYPE_MOSTLY_Q5_1 },
    { GGML_TYPE_Q8_0,    LLAMA_FTYPE_MOSTLY_Q8_0 },
    { GGML_TYPE_Q2_K,    LLAMA_FTYPE_MOSTLY_Q2_K },
    { GGML_TYPE_Q3_K,    LLAMA_FTYPE_MOSTLY_Q3_K_M },
    { GGML_TYPE_Q4_K,    LLAMA_FTYPE_MOSTLY_Q4_K_M },
    { GGML_TYPE_Q5_K,    LLAMA_FTYPE_MOSTLY_Q5_K_M },
    { GGML_TYPE_Q6_K,    LLAMA_FTYPE_MOSTLY_Q6_K },
    { GGML_TYPE_TQ1_0,   LLAMA_FTYPE_MOSTLY_TQ1_0 },
    { GGML_TYPE_TQ2_0,   LLAMA_FTYPE_MOSTLY_TQ2_0 },
    { GGML_TYPE_IQ2_XXS, LLAMA_FTYPE_MOSTLY_IQ2_XXS },
    { GGML_TYPE_IQ2_XS,  LLAMA_FTYPE_MOSTLY_IQ2_XS },
    { GGML_TYPE_IQ2_S,   LLAMA_FTYPE_MOSTLY_IQ2_S },
    { GGML_TYPE_IQ3_XXS, LLAMA_FTYPE_MOSTLY_IQ3_XXS },
    { GGML_TYPE_IQ1_S,   LLAMA_FTYPE_MOSTLY_IQ1_S },
    { GGML_TYPE_IQ1_M,   LLAMA_FTYPE_MOSTLY_IQ1_M },
    { GGML_TYPE_IQ4_NL,  LLAMA_FTYPE_MOSTLY_IQ4_NL },
    { GGML_TYPE_IQ4_XS,  LLAMA_FTYPE_MOSTLY_IQ4_XS },
    { GGML_TYPE_IQ3_S,   LLAMA_FTYPE_MOSTLY_IQ3_S },
    { GGML_TYPE_NVFP4,   LLAMA_FTYPE_MOSTLY_NVFP4 },
    { GGML_TYPE_Q1_0,    LLAMA_FTYPE_MOSTLY_Q1_0 },
    { GGML_TYPE_Q2_0,    LLAMA_FTYPE_MOSTLY_Q2_0 },
    { GGML_TYPE_F8_E4M3, LLAMA_FTYPE_MOSTLY_F8_E4M3 },
};

static const char * const PLE_TENSOR_NAME = "per_layer_token_embd.weight";

// a GGUF that holds nothing but the per-layer embedding table may stand outside the split numbering
static bool is_ple_only(const gguf_context * ctx) {
    return gguf_get_n_tensors(ctx) == 1 && strcmp(gguf_get_tensor_name(ctx, 0), PLE_TENSOR_NAME) == 0;
}

static std::string file_name(const std::string & path) {
    return path.substr(path.find_last_of("/\\") + 1);
}

static const char * override_type_name(llama_model_kv_override_type type) {
    switch (type) {
        case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
        case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
        case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
        case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
    }
    return "unknown";
}

llama_model_loader::llama_tensor_weight::llama_tensor_weight(
        const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor)
        : idx(idx), tensor(tensor) {
    const char * name = ggml_get_name(tensor);
    const int64_t tid = gguf_find_tensor(gguf_ctx, name);
    if (tid < 0) {
        throw std::runtime_error(format("tensor '%s' not found in the model", name));
    }

    offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tid);
    const size_t end = offs + ggml_nbytes(tensor);
    if (end < offs || end > file->size()) {
        throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", name));
    }
}

int llama_model_loader::find_kv(const std::string & key, bool required) const {
    const int kid = gguf_find_key(metadata, key.c_str());
    if (kid < 0 && required) {
        throw std::runtime_error(format("key not found in model: %s", key.c_str()));
    }
    return kid;
}

int llama_model_loader::find_kv(const std::string & key, gguf_type type, bool required) const {
    const int kid = find_kv(key, required);
    if (kid >= 0 && gguf_get_kv_type(metadata, kid) != type) {
        throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
            key.c_str(), gguf_type_name(gguf_get_kv_type(metadata, kid)), gguf_type_name(type)));
    }
    return kid;
}

const llama_model_kv_override * llama_model_loader::find_override(const std::string & key, gguf_type type) const {
    const auto it = kv_overrides.find(key);
    if (it == kv_overrides.end()) {
        return nullptr;
    }
    const llama_model_kv_override & ovrd = it->second;

    const llama_model_kv_override_type expected =
        type == GGUF_TYPE_BOOL                                 ? LLAMA_KV_OVERRIDE_TYPE_BOOL  :
        type == GGUF_TYPE_STRING                               ? LLAMA_KV_OVERRIDE_TYPE_STR   :
        type == GGUF_TYPE_FLOAT32 || type == GGUF_TYPE_FLOAT64 ? LLAMA_KV_OVERRIDE_TYPE_FLOAT : LLAMA_KV_OVERRIDE_TYPE_INT;
    if (ovrd.tag != expected) {
        LLAMA_LOG_WARN("validate_override: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
            ovrd.key, override_type_name(expected), override_type_name(ovrd.tag));
        return nullptr;
    }

    const std::string value =
        expected == LLAMA_KV_OVERRIDE_TYPE_BOOL  ? (ovrd.val_bool ? "true" : "false") :
        expected == LLAMA_KV_OVERRIDE_TYPE_INT   ? std::to_string(ovrd.val_i64)       :
        expected == LLAMA_KV_OVERRIDE_TYPE_FLOAT ? format("%.6f", ovrd.val_f64)       : ovrd.val_str;
    LLAMA_LOG_INFO("validate_override: Using metadata override (%5s) '%s' = ", override_type_name(expected), ovrd.key);
    LLAMA_LOG_INFO("%s\n", value.c_str());
    return &ovrd;
}

llama_model_loader::arr_info llama_model_loader::find_arr(const std::string & key, gguf_type elem, bool allow_bool, bool required) const {
    const int kid = gguf_find_key(metadata, key.c_str());
    if (kid < 0 || gguf_get_kv_type(metadata, kid) != GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
        }
        return { -1, GGUF_TYPE_ARRAY, 0, nullptr };
    }

    // signed and unsigned 32-bit integers read as each other
    const auto family = [](gguf_type type) { return type == GGUF_TYPE_UINT32 ? GGUF_TYPE_INT32 : type; };

    const gguf_type type = gguf_get_arr_type(metadata, kid);
    const gguf_type stored = type == GGUF_TYPE_BOOL && allow_bool ? GGUF_TYPE_INT32 : family(type);
    if (stored != GGUF_TYPE_INT32 && stored != GGUF_TYPE_UINT64 && stored != GGUF_TYPE_FLOAT32 && stored != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
    }
    if (stored != family(elem)) {
        throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(type)));
    }

    return { kid, type, gguf_get_arr_n(metadata, kid), type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(metadata, kid) };
}

bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
    const std::string key = llm_kv(kid);

    const int id = find_kv(key, required);
    if (id < 0) {
        return false;
    }
    if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
        if (required) {
            throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
        }
        return false;
    }
    return get_key(key, result, required);
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : use_mmap(load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO),
          use_direct_io(load_mode == LLAMA_LOAD_MODE_DIRECT_IO),
          check_tensors(check_tensors), no_alloc(no_alloc), load_mtp(load_mtp),
          tensor_buft_overrides(param_tensor_buft_overrides_p),
          metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    for (const llama_model_kv_override * p = param_overrides_p; p && p->key[0] != 0; p++) {
        kv_overrides.insert({ p->key, *p });
    }

    // files of the split numbering, as opposed to extra shards appended after them
    size_t n_backbone_files = 1;

    // registers the tensors of the file opened last; with replaced_by set, a tensor of the numbered files gives way
    const auto add_weights = [&](ggml_context * ctx, const gguf_context * gguf, const char * replaced_by) {
        const uint16_t file_idx = files.size() - 1;
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            const std::string name = ggml_get_name(cur);
            const auto it = weights_map.find(name);
            if (it != weights_map.end()) {
                if (!replaced_by || it->second.idx >= n_backbone_files) {
                    throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", name.c_str()));
                }
                LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", "llama_model_loader", name.c_str(), replaced_by);
                n_elements -= ggml_nelements(it->second.tensor);
                n_bytes    -= ggml_nbytes(it->second.tensor);
                weights_map.erase(it);
            }
            weights_map.emplace(name, llama_tensor_weight(files.back().get(), file_idx, gguf, cur));
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
        }
    };

    const bool from_path = !fname.empty();
    const bool from_file = from_path || file != nullptr;

    struct ggml_context * ctx = nullptr;
    if (from_file) {
        const gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx };
        metadata_ptr.reset(from_path ? gguf_init_from_file(fname.c_str(), params) : gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(from_path
                ? format("%s: failed to load model from %s", __func__, fname.c_str())
                : format("%s: failed to load model from file pointer", __func__));
        }
        contexts.emplace_back(ctx);

        // a mapping places the tensors at their file offsets, so a GGUF embedded in a larger file has to be aligned in it
        if (!from_path && use_mmap) {
            const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
            if (gguf_get_data_offset(metadata) % tensor_align != 0) {
                throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                    __func__, gguf_get_data_offset(metadata), tensor_align));
            }
        }
    }

    get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
    llm_kv = LLM_KV(llm_arch_from_string(arch_name));

    if (from_file) {
        files.push_back(from_path ? std::make_unique<llama_file>(fname.c_str(), "rb", use_direct_io) : std::make_unique<llama_file>(file));
        add_weights(ctx, metadata, nullptr);
    }

    if (from_path) {
        const std::string kv_split_no     = llm_kv(LLM_KV_SPLIT_NO);
        const std::string kv_split_count  = llm_kv(LLM_KV_SPLIT_COUNT);
        const std::string kv_tensor_count = llm_kv(LLM_KV_SPLIT_TENSORS_COUNT);

        std::vector<std::string> paths = splits;
        size_t   n_backbone = 1;
        uint16_t n_split    = 0;
        get_key(kv_split_count, n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> buf(fname.size() + 1, 0);
            const int prefix_len = llama_split_prefix(buf.data(), buf.size(), fname.c_str(), idx, n_split);
            if (prefix_len > 0 || paths.empty()) {
                if (prefix_len <= 0) {
                    throw std::runtime_error(format("invalid split file name: %s", fname.c_str()));
                }
                const std::string prefix(buf.data(), prefix_len);

                // the numbered files come first; a given path of the same file name takes the place of its
                // numbered file (splits may lie in other directories), every other given path is an extra shard
                std::vector<std::string> given;
                given.swap(paths);
                for (int i = 0; i < n_split; i++) {
                    const int len = llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, n_split);
                    paths.emplace_back(buf.data(), len);
                }
                for (const std::string & path : given) {
                    const auto numbered_end = paths.begin() + n_split;
                    const auto numbered = std::find_if(paths.begin(), numbered_end, [&](const std::string & other) {
                        return file_name(other) == file_name(path);
                    });
                    if (numbered != numbered_end) {
                        *numbered = path;
                    } else {
                        paths.push_back(path);
                    }
                }
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // when an extra shard brings the per-layer embedding table, the numbered split that holds it may be absent
        bool ple_given = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }) };
            ple_given |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            const bool numbered = idx < n_backbone;

            if (ple_given && numbered) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }

            struct ggml_context * ctx_split = nullptr;
            gguf_context_ptr gguf { gguf_init_from_file(fname_split, { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_split }) };
            ggml_context_ptr ctx_split_ptr { ctx_split };
            if (!gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            const int kid_split_no = gguf_find_key(gguf.get(), kv_split_no.c_str());
            if (numbered) {
                if (kid_split_no < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(gguf.get(), kid_split_no) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t split_no = gguf_get_val_u16(gguf.get(), kid_split_no);
                if (split_no != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", split_no, fname_split, idx));
                }
                if (ple_given && is_ple_only(gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(gguf.get());
            } else {
                const bool declares_split = kid_split_no >= 0 ||
                    gguf_find_key(gguf.get(), kv_split_count.c_str()) >= 0 ||
                    gguf_find_key(gguf.get(), kv_tensor_count.c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    declares_split ? " (declared split numbering ignored)" : "");
            }

            files.push_back(std::make_unique<llama_file>(fname_split, "rb", use_direct_io));
            contexts.push_back(std::move(ctx_split_ptr));
            if (numbered) {
                n_backbone_files = files.size();
            }

            // only a table given on its own replaces a tensor of the model
            add_weights(ctx_split, gguf.get(), !numbered && is_ple_only(gguf.get()) ? fname_split : nullptr);
        }

        const bool strict = n_split > 1 && !has_extras;
        if (n_skipped > 0) {
            // the table given separately stands for exactly one tensor of the numbered files
            int declared_tensors = 0;
            get_key(kv_tensor_count, declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(kv_tensor_count, declared_tensors, strict);
            if (declared_tensors != (int) weights_map.size()) {
                if (strict) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();
    fver      = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, from_path ? fname.c_str() : "(file*)", llama_file_version_name(fver));

    const char * trace_env = getenv("LLAMA_TRACE");
    const bool trace = trace_env && atoi(trace_env) > 0;

    // the file type is guessed from the most frequent tensor type; the first type to reach the highest count wins
    std::map<enum ggml_type, uint32_t> n_type;
    uint32_t n_type_max = 0;
    enum ggml_type type_max = GGML_TYPE_F32;
    for (const auto & it : weights_map) {
        const ggml_tensor * tensor = it.second.tensor;
        const uint32_t n = ++n_type[tensor->type];
        if (n > n_type_max) {
            n_type_max = n;
            type_max   = tensor->type;
        }

        if (trace) {
            LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                    it.second.idx, ggml_get_name(tensor), ggml_type_name(tensor->type), llama_format_tensor_shape(tensor).c_str(),
                    ggml_nbytes(tensor)/1024.0f/1024.0f);
        }
    }

    const auto guess = std::find_if(std::begin(FTYPE_OF_TYPE), std::end(FTYPE_OF_TYPE), [&](const auto & entry) {
        return entry.first == type_max;
    });
    if (guess == std::end(FTYPE_OF_TYPE)) {
        LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
    }
    ftype = (llama_ftype) ((guess == std::end(FTYPE_OF_TYPE) ? LLAMA_FTYPE_ALL_F32 : guess->second) | LLAMA_FTYPE_GUESSED);

    uint32_t ftype_val = 0;
    if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
        ftype = (llama_ftype) ftype_val;
    }

    LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

    for (int i = 0; i < n_kv; i++) {
        const enum gguf_type type = gguf_get_kv_type(metadata, i);
        const std::string type_name = type != GGUF_TYPE_ARRAY ? gguf_type_name(type) :
            format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i));

        const size_t max_len = 40;
        std::string value = gguf_kv_to_str(metadata, i, max_len);
        if (value.size() > max_len) {
            value = std::string(value.substr(0, max_len - 3).c_str()) + "...";
        }
        replace_all(value, "\n", "\\n");

        LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, gguf_get_key(metadata, i), type_name.c_str(), value.c_str());
    }

    for (const auto & kv : n_type) {
        LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
    }

    if (use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        use_mmap = false;
    }
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    const auto it = weights_map.find(name);
    return it == weights_map.end() ? nullptr : &it->second;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    if (const llama_tensor_weight * weight = get_weight(name)) {
        return *weight;
    }
    throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    return weight ? weight->tensor : nullptr;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    if (struct ggml_tensor * tensor = get_tensor_meta(name.c_str())) {
        return tensor;
    }
    throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());
    if (cur == nullptr) {
        if (required) {
            throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
        }
        return nullptr;
    }

    bool matches;
    if (allow_reshape) {
        int64_t n_expected = 1;
        for (const int64_t n : ne) {
            n_expected *= n;
        }
        matches = n_expected == ggml_nelements(cur);
    } else {
        matches = true;
        for (size_t i = 0; i < GGML_MAX_DIMS; i++) {
            matches = matches && cur->ne[i] == (i < ne.size() ? ne[i] : 1);
        }
    }
    if (!matches) {
        throw std::runtime_error(format("%s: tensor '%s' has wrong shape; expected %s, got %s",
            __func__, name.c_str(), llama_format_tensor_shape(ne).c_str(), llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// whether dev can run op on the weight w when w lies in a buffer of type buft:
// builds the op as the graphs use it, with stand-in operands, and asks the device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_context_ptr ctx_ptr { ggml_init({ /*.mem_size =*/ ggml_tensor_overhead()*8, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true }) };
    if (!ctx_ptr) {
        throw std::runtime_error("failed to create ggml context");
    }
    ggml_context * ctx = ctx_ptr.get();

    const auto f32 = [ctx](int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
    };
    const auto i32 = [ctx](int64_t n0, int64_t n1 = 1) {
        return ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n0, n1);
    };
    const auto scale = [&]() -> ggml_tensor * {
        return scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
    };
    const auto like_w = [&] { return f32(w->ne[0], w->ne[1], w->ne[2], w->ne[3]); };

    const int64_t n_tokens = 512;
    const int64_t n_seqs   = 3;

    ggml_tensor * probe = nullptr;
    switch (op) {
        case GGML_OP_GET_ROWS:
            probe = ggml_get_rows(ctx, w, i32(n_tokens));
            break;
        case GGML_OP_SET_ROWS:
            // w holds the row indices
            probe = ggml_set_rows(ctx, f32(1, w->ne[0]), f32(1, w->ne[0]), w);
            break;
        case GGML_OP_MUL_MAT:
            probe = ggml_mul_mat_ext(ctx, w, f32(w->ne[0], n_tokens, w->ne[2], w->ne[3]), scale(), nullptr);
            break;
        case GGML_OP_MUL_MAT_ID: {
            // expert routing, or routing between embedded adapters, which picks one
            const int n_ids = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
            GGML_ASSERT(n_ids > 0);
            probe = ggml_mul_mat_id_ext(ctx, w, f32(w->ne[0], n_ids, n_tokens), i32(n_ids, n_tokens), scale(), nullptr);
        } break;
        case GGML_OP_ADD:
            probe = ggml_add(ctx, like_w(), w);
            break;
        case GGML_OP_ADD_ID: {
            const int n_ids = hparams.n_expert_used_max();
            GGML_ASSERT(n_ids > 0);
            probe = ggml_add_id(ctx, f32(w->ne[0], n_ids, n_tokens), w, i32(n_ids, n_tokens));
        } break;
        case GGML_OP_MUL:
            probe = ggml_mul(ctx, like_w(), w);
            break;
        case GGML_OP_DIV:
            probe = ggml_div(ctx, f32(w->ne[0]), w);
            break;
        case GGML_OP_ROPE:
            probe = ggml_rope_ext(ctx, f32(hparams.n_embd_head_v(), hparams.n_head(), n_tokens), i32(n_tokens), w,
                0, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            break;
        case GGML_OP_SSM_CONV:
            probe = ggml_ssm_conv(ctx, f32(w->ne[0] - 1 + n_tokens, w->ne[1], n_seqs), w);
            break;
        case GGML_OP_SSM_SCAN: {
            // w is ssm_a: one state value per head for Mamba-2, d_state values for Mamba-1
            const int64_t d_state  = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
            const int64_t n_head   = w->ne[1];
            const int64_t head_dim = hparams.ssm_d_inner / n_head;
            const int64_t n_group  = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
            probe = ggml_ssm_scan(ctx,
                f32(d_state, head_dim, n_head, n_seqs),
                f32(head_dim, n_head, n_tokens, n_seqs),
                f32(n_head, n_tokens, n_seqs),
                w,
                f32(d_state, n_group, n_tokens, n_seqs),
                f32(d_state, n_group, n_tokens, n_seqs),
                i32(n_seqs), /*K=*/ 1);
        } break;
        case GGML_OP_RWKV_WKV6: {
            // arbitrary sizes: the shapes are not checked against w
            const int64_t n = 123;
            probe = ggml_rwkv_wkv6(ctx, f32(n, n, n), f32(n, n, n), f32(n, n, n), w, f32(n, n, n), f32(n, n, n, n));
        } break;
        case GGML_OP_IM2COL:
            probe = ggml_im2col(ctx, w, f32(hparams.n_embd_inp(), w->ne[1]), 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            break;
        case GGML_OP_SCALE:
            probe = ggml_scale(ctx, w, 1.0f);
            break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // the device tells the buffer type from the buffer of the weight, so lend it an empty one
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    const bool supported = ggml_backend_dev_supports_op(dev, probe);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return supported;
}

static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & [dev, buft] : *buft_list) {
        if (weight_buft_supported(hparams, tensor, scale_meta, op, buft, dev)) {
            return buft;
        }
    }
    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    const size_t size = ggml_nbytes(t);

    // reading lazily has an overhead that only pays off for big tensors
    const size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode == LLAMA_LAZY_MODE_OFF || (mode != LLAMA_LAZY_MODE_ON && size <= auto_min_size)) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), size/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + size);
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n", __func__, name.c_str(), size/1024/1024);
    }

    return true;
}

// shape ne, padded with ones, with the strides of a contiguous tensor
static void set_shape(ggml_tensor & t, const std::initializer_list<int64_t> & ne) {
    for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
        t.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
    }
    t.nb[0] = ggml_type_size(t.type);
    t.nb[1] = ggml_row_size(t.type, t.ne[0]);
    for (size_t dim = 2; dim < GGML_MAX_DIMS; dim++) {
        t.nb[dim] = t.nb[dim - 1]*t.ne[dim - 1];
    }
}

static bool suffix_is(const LLM_TN_IMPL & tn, const char * suffix) {
    return tn.suffix != nullptr && strcmp(tn.suffix, suffix) == 0;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const std::string name = tn.str();

    // without files the model is made of user tensors: the caller's metadata only tells their types
    const bool is_virtual = files.empty();
    const bool duplicated = flags & TENSOR_DUPLICATED;

    ggml_tensor t_meta = {};
    bool is_lazy = false;

    if (is_virtual) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        // a tensor that is not required may be asked for with dimensions that do not exist
        if ((flags & TENSOR_NOT_REQUIRED) && std::any_of(ne.begin(), ne.end(), [](int64_t n) { return n <= 0; })) {
            return nullptr;
        }

        const int64_t tid = gguf_find_tensor(metadata, name.c_str());
        t_meta.type = tid != -1 ? gguf_get_tensor_type(metadata, tid) : GGML_TYPE_F32;
        set_shape(t_meta, ne);
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            GGML_ASSERT(t_meta.ne[dim] >= 1 && t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, name.c_str());
    } else {
        LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, name.c_str());
        const struct ggml_tensor * cur = check_tensor_dims(name, ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
        if (cur == nullptr) {
            return nullptr;
        }

        if (flags & TENSOR_READ_LAZY) {
            // a pass that only measures memory (no_alloc) decides the same way, but records nothing
            is_lazy = lazy.add(name, cur, no_alloc ? nullptr : &require_weight(name.c_str()));
        }

        t_meta = *cur;
        if (flags & TENSOR_ALLOW_RESHAPE) {
            set_shape(t_meta, ne);
        }
        GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));
    }

    // null: the tensor is not used
    const auto select_buft = [&]() -> ggml_backend_buffer_type_t {
        // a token embedding that is loaded a second time serves as the output layer
        const llm_tensor role = tn.tensor == LLM_TENSOR_TOKEN_EMBD && duplicated ? LLM_TENSOR_OUTPUT : tn.tensor;

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(role);
        } catch (const std::out_of_range &) {
            throw std::runtime_error(format("missing tensor info mapping for %s", name.c_str()));
        }

        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(&t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", name.c_str(), nbytes);

            size_data -= nbytes;
            n_created++;
            return nullptr;
        }

        const bool is_matmul        = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && suffix_is(tn, "weight") && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && (suffix_is(tn, "scale") || suffix_is(tn, "input_scale"));

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta.type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                name.c_str(), ggml_type_name(t_meta.type)));
        }

        const auto sibling = [&](const char * suffix) {
            return LLM_TN_IMPL(tn.arch, tn.tensor, suffix, tn.bid, tn.xid).str();
        };

        // a scale is an operand of the matmul of its weight, so it goes to the device of the weight
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(sibling("weight"));
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // the extra buffer types of the CPU (repacked layouts) hold weights only
                const bool cpu_extra = dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second);
                return cpu_extra ? ggml_backend_dev_buffer_type(dev) : it->second;
            }
        }

        const ggml_op op =
            suffix_is(tn, "bias") ? (info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD) :
            is_matmul_scale       ? GGML_OP_MUL :
            hparams.router_layer >= 0 && (suffix_is(tn, "lora_a") || suffix_is(tn, "lora_b")) ? GGML_OP_MUL_MAT_ID : info.op;

        const bool per_layer = info.layer != LLM_TENSOR_LAYER_INPUT && info.layer != LLM_TENSOR_LAYER_OUTPUT;
        if (!per_layer && tn.bid != -1) {
            GGML_ABORT("input/output layer tensor %s used with a layer number", name.c_str());
        }
        if (per_layer && tn.bid == -1) {
            GGML_ABORT("repeating layer tensor %s used without a layer number", name.c_str());
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight) {
            const std::string scale_name = sibling("scale");
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && is_virtual) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta.type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    name.c_str(), ggml_type_name(t_meta.type), scale_name.c_str()));
            }
            if (scale_meta && !ggml_is_scalar(scale_meta)) {
                const int64_t * sne = scale_meta->ne;
                // the weight is [n_in, n_out] for a matmul and [n_in, n_out, n_expert] for a matmul by id
                if (op == GGML_OP_MUL_MAT && !(ggml_is_vector(scale_meta) && sne[0] == t_meta.ne[1])) {
                    throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
                }
                if (op == GGML_OP_MUL_MAT_ID && !(ggml_is_vector(scale_meta) && sne[0] == t_meta.ne[2]) &&
                        !(sne[0] == t_meta.ne[1] && sne[1] == t_meta.ne[2] && sne[2] == 1 && sne[3] == 1)) {
                    throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
                }
            }
        }

        ggml_backend_buffer_type_t buft = nullptr;
        if (is_lazy) {
            buft = lazy_read::buft();
        } else {
            const buft_list_t * buft_list = nullptr;
            switch (info.layer) {
                case LLM_TENSOR_LAYER_INPUT:  buft_list = buft_list_input;  break;
                case LLM_TENSOR_LAYER_OUTPUT: buft_list = buft_list_output; break;
                case LLM_TENSOR_LAYER_REPEATING:
                    GGML_ASSERT(buft_list_layer != nullptr);
                    buft_list = buft_list_layer;
                    break;
                default:
                    GGML_ABORT("invalid layer %d for tensor %s", info.layer, name.c_str());
            }

            for (const auto * ovrd = tensor_buft_overrides; ovrd && ovrd->pattern != nullptr; ++ovrd) {
                if (!std::regex_search(name, std::regex(ovrd->pattern))) {
                    continue;
                }
                buft = ovrd->buft;
                if (buft == ggml_backend_cpu_buffer_type()) {
                    // on the CPU the extra buffer types are candidates as well
                    buft = select_weight_buft(hparams, &t_meta, scale_meta, op, buft_list_cpu);
                    if (use_mmap) {
                        static std::once_flag warned;
                        std::call_once(warned, [] {
                            LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                        });
                    }
                }

                LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                        name.c_str(), ggml_nbytes(&t_meta) / 1024 / 1024, ggml_type_name(t_meta.type), ggml_backend_buft_name(buft));
                break;
            }

            if (!buft) {
                buft = select_weight_buft(hparams, &t_meta, scale_meta, op, buft_list);
                if (!buft) {
                    throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", name.c_str()));
                }
            }

            // mapped data is used in place, which a host buffer of a device cannot do
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (use_mmap && dev && buft == ggml_backend_dev_host_buffer_type(dev)) {
                buft = lazy_read::buft();
            }

            const ggml_backend_buffer_type_t preferred = buft_list->front().second;
            if (buft != preferred && n_tensors_moved++ == 0) {
                first_tensor_moved_name      = t_meta.name;
                first_tensor_moved_type_name = ggml_type_name(t_meta.type);
                first_moved_from_buft        = preferred;
                first_moved_to_buft          = buft;
            }
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[name] = buft;
        }
        return buft;
    };

    const ggml_backend_buffer_type_t buft = select_buft();
    if (is_virtual) {
        GGML_ASSERT(buft != nullptr);
    } else if (buft == nullptr) {
        return nullptr;
    }

    ggml_context_ptr & ctx_ptr = ctx_map[{ buft, is_lazy }];
    if (!ctx_ptr) {
        // room for every tensor of the files, the duplicated output and two duplicated rope tensors per layer
        size_t max_n_tensors = n_tensors + 1 + hparams.n_layer()*2;
        if (is_virtual) {
            max_n_tensors += hparams.n_layer()*256; // no file tells the count; no model comes near this
        }
        ctx_ptr.reset(ggml_init({ /*.mem_size =*/ ggml_tensor_overhead()*max_n_tensors, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true }));
        if (!ctx_ptr) {
            ctx_map.erase({ buft, is_lazy });
            throw std::runtime_error("failed to create ggml context");
        }
    }
    ggml_context * ctx = ctx_ptr.get();

    if (is_virtual) {
        struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(tensor, name.c_str());
        return tensor;
    }

    // a duplicate that lands in the context of its original is the same tensor
    if (duplicated) {
        if (struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str())) {
            return tensor;
        }
    }

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::vector<const ggml_tensor *> created;
    std::unordered_set<std::string> names;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.push_back(t);
            names.insert(ggml_get_name(t));
        }
    }

    const std::string weight_suffix = ".weight";
    for (const ggml_tensor * t : created) {
        if (!ggml_needs_scale(t->type)) {
            continue;
        }
        std::string scale_name = ggml_get_name(t);
        const size_t stem = scale_name.size() - weight_suffix.size();
        if (scale_name.size() > weight_suffix.size() && scale_name.compare(stem, std::string::npos, weight_suffix) == 0) {
            scale_name.resize(stem);
        }
        scale_name += ".scale";
        if (!names.count(scale_name)) {
            throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
        }
    }

    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // lazy tensors are read through a mapping whatever the load mode is
    if (use_mmap || lazy.any()) {
        bool is_numa = false;
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            auto * is_numa_fn = (decltype(ggml_is_numa) *)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cpu_is_numa");
            is_numa = is_numa_fn && is_numa_fn();
        }

        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            auto mapping = std::make_unique<llama_mmap>(files[idx].get(), prefetch && use_mmap ? (size_t) -1 : 0, is_numa, lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                mlock_mmaps->push_back(std::make_unique<llama_mlock>());
                mlock_mmaps->back()->init(mapping->addr());
            }
            mappings.push_back(std::move(mapping));
        }
    }

    // what load progress is measured against
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// sorts the ranges and joins those that overlap or touch
static void join_ranges(mapping_ranges & ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    size_t n = 0;
    for (const auto & range : ranges) {
        if (n > 0 && range.first <= ranges[n - 1].last) {
            ranges[n - 1].last = std::max(ranges[n - 1].last, range.last);
        } else {
            ranges[n++] = range;
        }
    }
    ranges.resize(n);
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // a weight that this context shares with another one (e.g. the token embedding) is its own, not foreign
    std::unordered_set<const llama_tensor_weight *> own_weights;
    mapping_ranges own;
    mapping_ranges foreign;

    const auto collect = [&](ggml_context * from, bool is_own) {
        for (ggml_tensor * tensor = ggml_get_first_tensor(from); tensor; tensor = ggml_get_next_tensor(from, tensor)) {
            const llama_tensor_weight * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx) {
                continue;
            }
            if (is_own) {
                own_weights.insert(weight);
            } else if (own_weights.count(weight)) {
                continue;
            }
            (is_own ? own : foreign).push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    };

    collect(ctx, true);
    for (const auto & it : ctx_map) {
        if (it.second && it.second.get() != ctx) {
            collect(it.second.get(), false);
        }
    }
    join_ranges(own);
    join_ranges(foreign);

    // own minus foreign: both are sorted and disjoint, so one forward walk over foreign serves all of own
    mapping_ranges res;
    size_t i_foreign = 0;
    for (mapping_range range : own) {
        while (i_foreign < foreign.size() && foreign[i_foreign].last <= range.first) {
            i_foreign++;
        }
        for (size_t i = i_foreign; i < foreign.size() && foreign[i].first < range.last; i++) {
            if (foreign[i].first > range.first) {
                res.push_back({ range.first, foreign[i].first });
            }
            range.first = std::max(range.first, foreign[i].last);
        }
        if (range.first < range.last) {
            res.push_back(range);
        }
    }

    return res;
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (use_mmap) {
        mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
    }
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;
    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        llama_file & file = *files[w.idx];
        file.seek(w.offs + offs, SEEK_SET);
        file.read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

namespace {

// Uploads tensor data to a device from pinned host memory without waiting for each copy:
// a ring of staging buffers, each with an event that tells when its last upload is done.
struct async_uploader {
    // 4 buffers of 1 MiB suit a single NVMe drive; a RAID may want more or larger ones
    static constexpr size_t n_buffers = 4;

    ggml_backend_t backend = nullptr; // null: uploads are synchronous
    std::vector<ggml_backend_buffer_t> buffers;
    std::vector<ggml_backend_event_t>  events;
    size_t next = 0;

    async_uploader() = default;
    async_uploader(const async_uploader &) = delete;

    // leaves backend null when the device of buf cannot upload asynchronously
    void init(ggml_backend_buffer_t buf, size_t buffer_size) {
        const char * func = "load_all_data";
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func, ggml_backend_buft_name(buft));
            return;
        }
        const char * dev_name = ggml_backend_dev_name(dev);

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), dev_name);
            return;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func, dev_name);
            return;
        }

        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func, dev_name);
            return;
        }

        for (size_t i = 0; i < n_buffers; i++) {
            ggml_backend_buffer_t host_buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);
            if (!host_buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func, dev_name);
                return;
            }
            buffers.push_back(host_buf);

            ggml_backend_event_t event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func, dev_name);
                return;
            }
            events.push_back(event);
        }

        backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func, dev_name);
            return;
        }

        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", func,
            ggml_backend_dev_name(ggml_backend_get_device(backend)), ggml_backend_buft_name(buft), ggml_backend_name(backend));
    }

    // reads the n_size bytes of cur at file offset offs in aligned chunks of at most buffer_size bytes and uploads them
    void upload(llama_file & file, ggml_tensor * cur, size_t offs, size_t n_size, size_t buffer_size) {
        const size_t align      = file.read_alignment();
        const size_t data_end   = offs + n_size;
        const size_t read_begin = offs & ~(align - 1);
        const size_t read_end   = (data_end + align - 1) & ~(align - 1);
        file.seek(read_begin, SEEK_SET);

        size_t n_uploaded = 0;
        for (size_t pos = read_begin; pos < read_end; next = (next + 1) % n_buffers) {
            const size_t read_size = std::min(buffer_size, read_end - pos);
            uint8_t * dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(buffers[next]), align);

            // the buffer is free once its previous upload is done
            ggml_backend_event_synchronize(events[next]);
            file.read_raw_unsafe(dst, read_size);

            // the part of the chunk that is tensor data: all of it but the alignment padding at both ends
            const size_t first = std::max(pos, offs);
            const size_t last  = std::min(pos + read_size, data_end);
            ggml_backend_tensor_set_async(backend, cur, dst + (first - pos), n_uploaded, last - first);
            ggml_backend_event_record(events[next], backend);

            n_uploaded += last - first;
            pos        += read_size;
        }
    }

    void release() {
        for (ggml_backend_event_t event : events) {
            ggml_backend_event_synchronize(event);
            ggml_backend_event_free(event);
        }
        for (ggml_backend_buffer_t buf : buffers) {
            ggml_backend_buffer_free(buf);
        }
        ggml_backend_free(backend);

        events.clear();
        buffers.clear();
        backend = nullptr;
    }

    ~async_uploader() {
        release();
    }
};

} // namespace

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }

    if (files.empty()) {
        for (ggml_tensor * t : tensors) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1024 * 1024;

    // data read from a file (no mmap) reaches a device from pinned memory, asynchronously where the device can
    async_uploader uploader;
    if (!use_mmap && !check_tensors) {
        uploader.init(bufs.empty() ? nullptr : bufs[0], buffer_size);
    }

    const auto is_staged = [](const ggml_tensor * t) {
        return t->buffer && !ggml_backend_buffer_is_host(t->buffer);
    };

    // without mmap, a tensor of a non-host buffer passes through a staging buffer of its size: taking these
    // first and biggest-first, the largest staging buffer exists while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [&](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = is_staged(a);
            const bool staged_b = is_staged(b);
            return staged_a != staged_b ? staged_a : staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    std::vector<std::pair<ggml_tensor *, std::future<bool>>> validations;
    const auto validate_async = [&](ggml_tensor * t, const void * data, size_t size) {
        if (check_tensors) {
            validations.emplace_back(t, std::async(std::launch::async, [t, data, size] {
                return ggml_validate_row_data(t->type, data, size);
            }));
        }
    };

    // reused across tensors: a fresh allocation for each one would page fault all over again. It comes from the
    // CPU buffer type, whose memory goes back to the OS at once when freed (vm_allocate on Apple platforms)
    ggml_backend_buffer_ptr staging;

    for (ggml_tensor * cur : tensors) {
        const llama_tensor_weight * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // e.g. a tensor made by splitting experts, which has no data of its own in the files
            continue;
        }

        if (progress_callback && !progress_callback((float) size_done / size_data, progress_callback_user_data)) {
            return false;
        }

        const size_t n_size = ggml_nbytes(cur);

        if (use_mmap || lazy.has(cur)) {
            uint8_t * data = (uint8_t *) mappings.at(weight->idx)->addr() + weight->offs;

            // the buffers wrap parts of the mappings: the one around this tensor's data, if any, takes the tensor in place
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (ggml_backend_buffer_t buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            validate_async(cur, data, n_size);

            GGML_ASSERT(buf_mmap || cur->data);
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking would fault a lazy tensor in as a whole
                if (lmlocks && !lazy.has(cur)) {
                    lmlocks->at(weight->idx)->grow_to(weight->offs + n_size);
                }

                auto & used = mmaps_used[weight->idx];
                used.first  = std::min(used.first,  weight->offs);
                used.second = std::max(used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            llama_file & file = *files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                file.seek(weight->offs, SEEK_SET);
                file.read_raw(cur->data, n_size);
                validate_async(cur, cur->data, n_size);
            } else if (uploader.backend) {
                uploader.upload(file, cur, weight->offs, n_size, buffer_size);
            } else {
                // read the aligned range around the tensor, as direct I/O needs it, and use the data inside it
                const size_t align      = file.read_alignment();
                const size_t read_begin = weight->offs & ~(align - 1);
                const size_t pad        = weight->offs - read_begin;
                const size_t read_size  = (pad + n_size + align - 1) & ~(align - 1);
                const size_t need       = read_size + align - 1;

                // a buffer more than twice too large is replaced, so that with tensors coming biggest-first the peak stays near one tensor
                const size_t have = staging ? ggml_backend_buffer_get_size(staging.get()) : 0;
                if (!staging || have < need || have > 2*need) {
                    staging.reset(); // before allocating, so that the two never coexist
                    staging.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), need));
                    if (!staging) {
                        throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", need));
                    }
                }
                uint8_t * dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(staging.get()), align);
                file.seek(read_begin, SEEK_SET);
                file.read_raw_unsafe(dst, read_size);

                ggml_backend_tensor_set(cur, dst + pad, 0, n_size);
                if (check_tensors && !ggml_validate_row_data(cur->type, dst + pad, n_size)) {
                    throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                }
            }
        }

        size_done += n_size;
    }

    uploader.release();

    bool validation_failed = false;
    for (auto & [tensor, valid] : validations) {
        if (!valid.get()) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(tensor));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // after the last context: drop the parts of the mappings that no tensor uses in place (metadata, offloaded tensors)
    if (size_done >= size_data) {
        if (use_mmap) {
            for (size_t idx = 0; idx < mappings.size(); idx++) {
                const auto & used = mmaps_used.at(idx);
                mappings[idx]->unmap_fragment(0, used.first);
                if (used.second != 0) {
                    mappings[idx]->unmap_fragment(used.second, mappings[idx]->size());
                }
            }
        }
        if (progress_callback) {
            // a cancellation still counts here: the caller frees what was loaded
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    const bool   in_gib = n_bytes >= 1024u*1024*1024;
    const double size   = n_bytes/1024.0/1024.0/(in_gib ? 1024.0 : 1.0);

    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    LLAMA_LOG_INFO("%s: file size   = %.2f %s (%.2f BPW) \n", __func__, size, in_gib ? "GiB" : "MiB", n_bytes*8.0/n_elements);
}
