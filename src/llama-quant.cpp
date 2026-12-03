#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-ext.h"

#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <regex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#define FT(id) LLAMA_FTYPE_MOSTLY_##id

using side_data  = std::unordered_map<std::string, std::vector<float>>;
using weight_ptr = const llama_model_loader::llama_tensor_weight *;

enum tensor_role {
    ROLE_TOKEN_EMBD,
    ROLE_ATTN_Q,
    ROLE_ATTN_V,
    ROLE_ATTN_K,
    ROLE_ATTN_QKV,
    ROLE_ATTN_KV_B,
    ROLE_ATTN_OUTPUT,
    ROLE_ATTN_GATE,
    ROLE_FFN_UP,
    ROLE_FFN_GATE,
    ROLE_FFN_DOWN,
    ROLE_FFN_LATENT,
    ROLE_OUTPUT,
    ROLE_OTHER,
};

static const size_t LLAMA_QUANT_MAX_BUF_SIZE = 8ull*1024*1024*1024;

// finds the layer number of a tensor name
static bool match_blk(const std::string & name, std::smatch & match) {
    static const std::regex pattern(R"(blk\.(\d+)\.)");
    return std::regex_search(name, match, pattern);
}

template <typename T>
static bool is_in(T value, std::initializer_list<T> set) {
    return std::find(set.begin(), set.end(), value) != set.end();
}

static bool has_any(const std::string & name, std::initializer_list<const char *> parts) {
    return std::any_of(parts.begin(), parts.end(), [&](const char * part) { return name.find(part) != std::string::npos; });
}

static bool starts_with(const std::string & name, const char * prefix) {
    return name.rfind(prefix, 0) == 0;
}

static void write_zeros(std::ofstream & file, size_t n) {
    const std::vector<char> zeros(n);
    file.write(zeros.data(), n);
}

// The name of a tensor after the layers in prune are removed and the later ones renumbered: empty for a pruned layer.
// mapped records old layer -> new number ("" when pruned), next_id is the next free number.
static std::string remap_layer(const std::string & orig_name, const std::vector<int> & prune, std::map<int, std::string> & mapped, int & next_id) {
    std::smatch match;
    if (prune.empty() || !match_blk(orig_name, match)) {
        return orig_name;
    }

    const int blk = std::stoi(match[1]);
    auto it = mapped.find(blk);
    if (it == mapped.end()) {
        std::string id;
        if (std::find(prune.begin(), prune.end(), blk) == prune.end()) {
            if (blk < prune.front()) {
                next_id = blk;
            }
            id = std::to_string(next_id++);
        }
        it = mapped.emplace(blk, id).first;
    }

    return it->second.empty() ? "" : std::string(orig_name).replace(match.position(1), match.length(1), it->second);
}

// the name a renumbered tensor had in the input file, which is the one the imatrix knows
static std::string remap_imatrix(const std::string & orig_name, const std::map<int, std::string> & mapped) {
    std::smatch match;
    if (mapped.empty() || !match_blk(orig_name, match)) {
        return orig_name;
    }

    for (const auto & [old_blk, new_id] : mapped) {
        if (new_id == match[1]) {
            return std::string(orig_name).replace(match.position(1), match.length(1), std::to_string(old_blk));
        }
    }

    GGML_ABORT("\n%s: imatrix mapping error for %s\n", __func__, orig_name.c_str());
}

static bool tensor_name_match_token_embd(const char * tensor_name) {
    return std::strcmp(tensor_name, "token_embd.weight") == 0 || std::strcmp(tensor_name, "per_layer_token_embd.weight") == 0;
}

static bool tensor_name_match_output_weight(const char * tensor_name) {
    return std::strcmp(tensor_name, "output.weight") == 0;
}

// attn_k and attn_v of the layers from n_unused_from on, which read the kv cache of an earlier layer
static bool tensor_name_match_unused_kv(const std::string & tensor_name, int n_unused_from) {
    static const std::regex pattern(R"(^blk\.(\d+)\.attn_[kv]\.weight$)");
    std::smatch match;
    return n_unused_from >= 0 && std::regex_match(tensor_name, match, pattern) && std::stoi(match[1]) >= n_unused_from;
}

static tensor_role tensor_get_role(const std::string & tensor_name) {
    if (tensor_name_match_output_weight(tensor_name.c_str())) {
        return ROLE_OUTPUT;
    }
    if (tensor_name_match_token_embd(tensor_name.c_str())) {
        return ROLE_TOKEN_EMBD;
    }

    // the first match decides; attn_qkv_gate is [attn_qkv | attn_gate] in one weight
    static const std::pair<const char *, tensor_role> roles[] = {
        { "attn_qkv.weight",      ROLE_ATTN_QKV    },
        { "attn_qkv_gate.weight", ROLE_ATTN_QKV    },
        { "attn_kv_b.weight",     ROLE_ATTN_KV_B   },
        { "attn_v.weight",        ROLE_ATTN_V      },
        { "attn_k.weight",        ROLE_ATTN_K      },
        { "attn_q.weight",        ROLE_ATTN_Q      },
        { "attn_output.weight",   ROLE_ATTN_OUTPUT },
        { "ffn_up",               ROLE_FFN_UP      },
        { "ffn_gate",             ROLE_FFN_GATE    },
        { "ffn_latent",           ROLE_FFN_LATENT  },
        { "attn_gate.weight",     ROLE_ATTN_GATE   },
        { "ffn_down",             ROLE_FFN_DOWN    },
    };
    for (const auto & [part, role] : roles) {
        if (tensor_name.find(part) != std::string::npos) {
            return role;
        }
    }
    return ROLE_OTHER;
}

static bool role_is_attn_v(tensor_role role) {
    return role == ROLE_ATTN_V || role == ROLE_ATTN_QKV || role == ROLE_ATTN_KV_B;
}

struct quantize_state_impl {
    const llama_model                 & model;
    const llama_model_quantize_params * params;

    // the n_ are totals, the i_ count the tensors of that role seen so far
    int n_attention_wv = 0, n_ffn_down = 0, n_ffn_gate = 0, n_ffn_up = 0;
    int i_attention_wv = 0, i_ffn_down = 0, i_ffn_gate = 0, i_ffn_up = 0;
    int n_fallback     = 0;

    bool has_imatrix = false;

    // token_embd is also the output matrix: true until an output.weight is seen
    bool has_tied_embeddings = true;

    struct type_pattern {
        std::string pattern;
        std::regex  regex;
        ggml_type   type;
    };
    std::vector<type_pattern> tensor_type_patterns; // params->tt_overrides

    std::array<bool, GGML_TYPE_COUNT> ignored_types{}; // params->target_exclude
    bool has_ignored_types = false;

    quantize_state_impl(const llama_model & model, const llama_model_quantize_params * params) : model(model), params(params) {
        for (const auto * o = params->tt_overrides; o && o->pattern; o++) {
            tensor_type_patterns.push_back({ o->pattern, std::regex(o->pattern), o->type });
        }
        for (const auto * t = params->target_exclude; t && *t != GGML_TYPE_COUNT; t++) {
            if (*t >= 0 && *t < GGML_TYPE_COUNT) {
                ignored_types[*t] = has_ignored_types = true;
            }
        }
    }

    // the type of the first tt_overrides pattern found in the name, or GGML_TYPE_COUNT
    ggml_type type_override(const char * tensor_name) const {
        for (const auto & p : tensor_type_patterns) {
            if (std::regex_search(tensor_name, p.regex)) {
                return p.type;
            }
        }
        return GGML_TYPE_COUNT;
    }

    void count_roles(std::vector<struct tensor_metadata> & metadata);
};

struct tensor_metadata {
    std::string name;
    ggml_type   target_type;
    tensor_role role;
    std::string remapped_imatrix_name;
    bool        allows_quantization;
    bool        requires_imatrix;
};

void quantize_state_impl::count_roles(std::vector<tensor_metadata> & metadata) {
    for (auto & tm : metadata) {
        tm.role = tensor_get_role(tm.name);
        n_attention_wv += role_is_attn_v(tm.role);
        if (tm.role == ROLE_OUTPUT) {
            has_tied_embeddings = false;
        }
    }
    n_ffn_down = n_ffn_gate = n_ffn_up = (int) model.hparams.n_layer_all;
}

static void llama_tensor_dequantize_impl(ggml_type type, const void * data, float * f32_output, size_t nelements, int nthread) {
    const auto to_float = ggml_get_type_traits(type)->to_float;
    if (ggml_is_quantized(type) || ggml_needs_scale(type)) {
        if (to_float == nullptr) {
            throw std::runtime_error(format("type %s unsupported for integer quantization: no dequantization available", ggml_type_name(type)));
        }
    } else if (type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        throw std::runtime_error(format("cannot dequantize/convert tensor type %s", ggml_type_name(type)));
    }

    if (nthread < 2) {
        to_float(data, f32_output, nelements);
        return;
    }

    const size_t block_size = ggml_blck_size(type);
    GGML_ASSERT(nelements % block_size == 0);
    const size_t nblocks = nelements / block_size;

    std::vector<std::thread> workers;
    for (int i = 0; i < nthread; i++) {
        const size_t first = nblocks / nthread * i;
        const size_t count = i == nthread - 1 ? nblocks - first : nblocks / nthread;
        workers.emplace_back(to_float, (const uint8_t *) data + first * ggml_type_size(type), f32_output + first * block_size, count * block_size);
    }
    for (auto & w : workers) {
        w.join();
    }
}

static bool tensor_allows_quantization(const llama_model_quantize_params * params, llm_arch arch, const ggml_tensor * tensor) {
    if (params->only_copy || ggml_n_dims(tensor) < 2) {
        return false;
    }

    const std::string name = ggml_get_name(tensor);

    // weights only; for a name of 5 characters without "weight" both sides wrap to npos, as they always did
    if (name.rfind("weight") != name.size() - 6) {
        return false;
    }
    if (name == "output.weight" && !params->quantize_output_tensor) {
        return false;
    }
    if (name == LLM_TN(arch)(LLM_TENSOR_POS_EMBD, "weight") || name == LLM_TN(arch)(LLM_TENSOR_TOKEN_TYPES, "weight")) {
        return false;
    }

    if (has_any(name, {
            "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "engram_gate.weight",
            "altup", "laurel", "per_layer_model_proj",
            "ssm_conv1d", "shortconv.conv.weight", "conv2d_spatial.weight", "conv_dw",
            "indexer.k_proj.weight", "indexer.q_proj.weight",
            "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight",
            "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight",
            "time_mix_a0.weight", "time_mix_a1.weight", "time_mix_a2.weight",
            "time_mix_g1.weight", "time_mix_g2.weight",
            "time_mix_decay_w1.weight", "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight",
            "attn_rel_b.weight",
            ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_", ".rel_pos", ".patch_embd", ".patch_merger",
            "a.rvq.codebook", "mm.a.code_embd" })) {
        return false;
    }
    if (starts_with(name, "a.conv1d.") || starts_with(name, "a.gen.wav.quant.")) {
        return false;
    }

    switch (arch) {
        case LLM_ARCH_HY_V4_FLASH:
            return !has_any(name, { "engram_kv_b.weight", "engram_hc_scale.weight", "indexer_compressor_ape.weight" });
        case LLM_ARCH_LIMITE:
            return !has_any(name, { "attn_gate.weight", "attn_ve_gate.weight", "mudd_" });
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return !has_any(name, { "_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight", ".loop_" });
        case LLM_ARCH_ZAYA1:
            return !has_any(name, { "ffn_router_", "cca_conv_grp" });
        case LLM_ARCH_METIS16:
            return !starts_with(name, "depth_mem_") && !starts_with(name, "cont_")
                && !has_any(name, { "stream_embd", "attn_pass_lora", "ffn_exp_embd", "hc_" });
        case LLM_ARCH_KIMI_K31:
            return !has_any(name, { "indexer.attn_q_b", "indexer.attn_k", "indexer.proj" });
        case LLM_ARCH_GLM5_NEXT:
            return !has_any(name, {
                "hc_", "indexer.attn_q_b", "indexer.attn_k", "indexer.proj", "indexer_compressor_gate", "indexer_compressor_ape",
                "ssm_f_a.weight", "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight", "ssm_beta.weight",
                "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight" });
        case LLM_ARCH_XING4_0:
            return !has_any(name, { "hc_" });
        case LLM_ARCH_RAON1_MINI:
            return !has_any(name, { "hc_", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_rda.weight" });
        case LLM_ARCH_VLLM_DECISION2:
            return !starts_with(name, "decision.");
        default:
            return true;
    }
}

static bool is_iq_type(ggml_type type) {
    return is_in(type, { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                         GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS });
}

// the type with blocks of 32 that stands in for a type whose block size does not divide the row,
// or GGML_TYPE_COUNT when the type has small blocks already
static ggml_type fallback_type_for(ggml_type target_type) {
    if (is_iq_type(target_type) && target_type != GGML_TYPE_IQ4_NL) {
        return GGML_TYPE_IQ4_NL;
    }
    if (is_in(target_type, { GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0 })) {
        return GGML_TYPE_Q4_0;
    }
    static const std::pair<ggml_type, ggml_type> k_quants[] = {
        { GGML_TYPE_Q4_K, GGML_TYPE_Q5_0 },
        { GGML_TYPE_Q5_K, GGML_TYPE_Q5_1 },
        { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 },
    };
    for (const auto & [type, fallback] : k_quants) {
        if (type == target_type) {
            return fallback;
        }
    }
    if (ggml_blck_size(target_type) > 32) {
        throw std::runtime_error(format("no tensor type fallback is defined for type %s", ggml_type_name(target_type)));
    }
    return GGML_TYPE_COUNT;
}

static ggml_type tensor_type_fallback(quantize_state_impl & qs, const ggml_tensor * t, ggml_type target_type) {
    const int64_t ncols      = t->ne[0];
    const int64_t block_size = ggml_blck_size(target_type);
    if (ncols % block_size == 0) {
        return target_type;
    }

    qs.n_fallback++;
    LLAMA_LOG_WARN("warning: %-36s - ncols %6" PRId64 " not divisible by %3" PRId64 " (required for type %7s) ",
        t->name, ncols, block_size, ggml_type_name(target_type));

    ggml_type fallback = fallback_type_for(target_type);
    if (fallback == GGML_TYPE_COUNT || ncols % ggml_blck_size(fallback) != 0) {
        LLAMA_LOG_WARN("(WARNING: must use F16 due to unusual shape) ");
        fallback = GGML_TYPE_F16;
    }
    LLAMA_LOG_WARN("-> falling back to %7s\n", ggml_type_name(fallback));

    return fallback;
}

static double bits_per_weight(ggml_type t) {
    return 8.0 * ggml_type_size(t) / ggml_blck_size(t);
}

// The type of a tensor in a file of type ftype, from its role, its layer and the architecture. Advances the i_ counters of qs.
static ggml_type llama_tensor_get_type_impl(quantize_state_impl & qs, ggml_type new_type, const ggml_tensor * tensor, llama_ftype ftype, tensor_role role) {
    const std::string name    = ggml_get_name(tensor);
    const llm_arch    arch    = qs.model.arch;
    const auto      & hparams = qs.model.hparams;
    const bool        falcon  = arch == LLM_ARCH_FALCON;
    const bool        gqa4    = hparams.n_gqa() >= 4;
    const bool        expert8 = hparams.n_expert == 8;

    const auto ft = [ftype](std::initializer_list<llama_ftype> set) {
        return is_in(ftype, set);
    };
    const auto more_bits = [](int i_layer, int n_layers) {
        return i_layer < n_layers/8 || i_layer >= 7*n_layers/8 || (i_layer - n_layers/8) % 3 == 2;
    };
    // the layer of the tensor: the count so far, or with experts, which need not be consecutive, the one in its name
    const auto layer_of = [&](int i_layer, int n_layer) {
        if (hparams.n_expert > 1) {
            if (sscanf(name.c_str(), "blk.%d.", &i_layer) != 1) {
                throw std::runtime_error(format("Failed to determine layer for tensor %s", name.c_str()));
            }
            if (i_layer < 0 || i_layer >= n_layer) {
                throw std::runtime_error(format("Bad layer %d for tensor %s. Must be in [0, %d)", i_layer, name.c_str(), n_layer));
            }
        }
        return i_layer;
    };

    if (arch == LLM_ARCH_GLM5_NEXT && has_any(name, { "attn_q_a", "attn_q_b", "nextn.eh_proj" })
            && !is_in(new_type, { GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16 })) {
        return GGML_TYPE_Q8_0;
    }

    // the MLA latent projections stay at source precision where the floors at the end do not reach
    if (arch == LLM_ARCH_RAON1_MINI && ft({ FT(Q6_K), FT(Q8_0) })
            && has_any(name, { "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight" })) {
        return tensor->type;
    }

    if (arch == LLM_ARCH_MUSE_SPARK && (role == ROLE_FFN_LATENT || role == ROLE_ATTN_GATE)
            && ggml_is_quantized(new_type) && bits_per_weight(new_type) < bits_per_weight(GGML_TYPE_Q8_0)) {
        new_type = GGML_TYPE_Q8_0;
    }

    const bool iq_1_2   = ft({ FT(IQ2_XXS), FT(IQ2_XS), FT(IQ1_S), FT(IQ2_S), FT(IQ2_M), FT(IQ1_M) });
    const bool iq2_s_m  = ft({ FT(IQ2_S), FT(IQ2_M) });
    const bool iq3_mid  = ft({ FT(IQ3_XS) }); // IQ3_XS files use IQ3_XXS for the inner layers and for attn_q and attn_k

    if (role == ROLE_OUTPUT || (qs.has_tied_embeddings && role == ROLE_TOKEN_EMBD)) {
        if (qs.params->output_tensor_type < GGML_TYPE_COUNT) {
            new_type = qs.params->output_tensor_type;
        } else if (ft({ FT(MXFP4_MOE) }) || falcon || tensor->ne[0] % ggml_blck_size(new_type) != 0) {
            new_type = GGML_TYPE_Q8_0;
        } else if (iq_1_2 || ft({ FT(IQ3_XXS) })) {
            new_type = GGML_TYPE_Q5_K;
        } else if (new_type != GGML_TYPE_Q8_0) {
            new_type = GGML_TYPE_Q6_K;
        }
    } else if (ft({ FT(MXFP4_MOE) })) {
        const bool expert = has_any(name, { "_exps.", "_chexps." });
        new_type = expert ? GGML_TYPE_MXFP4 : GGML_TYPE_Q8_0;
    } else if (role == ROLE_TOKEN_EMBD) {
        if (qs.params->token_embedding_type < GGML_TYPE_COUNT) {
            new_type = qs.params->token_embedding_type;
        } else if (ft({ FT(IQ2_XXS), FT(IQ2_XS), FT(IQ1_S), FT(IQ1_M) })) {
            new_type = GGML_TYPE_Q2_K;
        } else if (iq2_s_m || ft({ FT(IQ3_XXS) })) {
            new_type = GGML_TYPE_IQ3_S;
        } else if (ft({ FT(TQ1_0), FT(TQ2_0), FT(Q2_0) })) {
            new_type = GGML_TYPE_Q4_K;
        }
    } else if (iq_1_2) {
        const ggml_type more = iq2_s_m ? GGML_TYPE_IQ3_S : GGML_TYPE_Q2_K;
        if (role_is_attn_v(role)) {
            new_type = gqa4 || hparams.n_expert >= 4 ? GGML_TYPE_Q4_K : more;
            qs.i_attention_wv++;
        } else if (expert8 && role == ROLE_ATTN_K) {
            new_type = GGML_TYPE_Q4_K;
        } else if (role == ROLE_FFN_DOWN) {
            if (qs.i_ffn_down < qs.n_ffn_down/8) {
                new_type = more;
            }
            qs.i_ffn_down++;
        } else if (role == ROLE_ATTN_OUTPUT) {
            if (expert8) {
                new_type = GGML_TYPE_Q5_K;
            } else if (ft({ FT(IQ1_S), FT(IQ1_M) })) {
                new_type = GGML_TYPE_IQ2_XXS;
            } else if (iq2_s_m) {
                new_type = GGML_TYPE_IQ3_S;
            }
        }
    } else if (role_is_attn_v(role)) {
        const int i_wv = qs.i_attention_wv++;
        if (ft({ FT(Q2_K) })) {
            new_type = gqa4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
        } else if (ft({ FT(Q2_K_S) }) && gqa4) {
            new_type = GGML_TYPE_Q4_K;
        } else if (ft({ FT(IQ3_XXS) })) {
            new_type = gqa4 ? GGML_TYPE_Q4_K : qs.has_imatrix ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ3_S;
        } else if (ft({ FT(IQ3_XS), FT(IQ3_S) }) && gqa4) {
            new_type = GGML_TYPE_Q4_K;
        } else if (ft({ FT(IQ3_M) })) {
            new_type = GGML_TYPE_Q4_K;
        } else if (ft({ FT(Q3_K_M) })) {
            new_type = i_wv < 2 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
        } else if (ft({ FT(Q3_K_L) })) {
            new_type = GGML_TYPE_Q5_K;
        } else if (ft({ FT(IQ4_NL), FT(IQ4_XS) }) && gqa4) {
            new_type = GGML_TYPE_Q5_K;
        } else if (ft({ FT(Q4_K_M), FT(Q5_K_M) }) && more_bits(i_wv, qs.n_attention_wv)) {
            new_type = GGML_TYPE_Q6_K;
        } else if (ft({ FT(Q4_K_S) }) && i_wv < 4) {
            new_type = GGML_TYPE_Q5_K;
        }
        // 8 heads share one attn_v in the 70B model, so it is 8 times smaller than attn_q: more bits cost little there
        if (qs.model.type == LLM_TYPE_70B && is_in(new_type, { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K })) {
            new_type = GGML_TYPE_Q5_K;
        }
        if (expert8) {
            new_type = GGML_TYPE_Q8_0;
        }
    } else if (role == ROLE_ATTN_K || role == ROLE_ATTN_Q) {
        if (expert8 && role == ROLE_ATTN_K) {
            new_type = GGML_TYPE_Q8_0;
        } else if (iq3_mid) {
            new_type = GGML_TYPE_IQ3_XXS;
        } else if (ft({ FT(IQ3_XXS) })) {
            new_type = GGML_TYPE_IQ2_S;
        }
    } else if (role == ROLE_FFN_DOWN) {
        const int  n_layer = qs.n_ffn_down;
        const int  i_layer = layer_of(qs.i_ffn_down++, n_layer);
        const bool first8  = i_layer < n_layer/8;
        const bool first16 = i_layer < n_layer/16;
        const bool more    = more_bits(i_layer, n_layer);

        if (ft({ FT(Q2_K) })) {
            new_type = GGML_TYPE_Q3_K;
        } else if (ft({ FT(Q2_K_S) })) {
            if (first8) {
                new_type = GGML_TYPE_Q4_K;
            }
        } else if (ft({ FT(IQ3_XXS) }) && !qs.has_imatrix) {
            new_type = first8 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
        } else if (ft({ FT(Q3_K_M) })) {
            new_type = first16 ? GGML_TYPE_Q5_K : !falcon || more ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K;
        } else if (ft({ FT(IQ3_M) }) && (first8 || (expert8 && more))) {
            new_type = GGML_TYPE_Q4_K;
        } else if (ft({ FT(Q3_K_L) })) {
            new_type = falcon ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
        } else if (ft({ FT(Q4_K_M) })) {
            if (!falcon) {
                if (more) {
                    new_type = GGML_TYPE_Q6_K;
                }
            } else {
                new_type = first16 ? GGML_TYPE_Q6_K : more ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
            }
        } else if (first8 && ft({ FT(IQ4_NL), FT(IQ4_XS) }) && !qs.has_imatrix) {
            new_type = GGML_TYPE_Q5_K;
        } else if (ft({ FT(Q5_K_M) }) && more) {
            new_type = GGML_TYPE_Q6_K;
        } else if (ft({ FT(Q4_K_S) }) && !falcon && first8) {
            new_type = GGML_TYPE_Q5_K;
        } else if (ft({ FT(Q4_0), FT(Q5_0) }) && qs.has_imatrix && first8) {
            // the first ffn_down layers are unstable in Q4_0 and Q5_0 even with an imatrix; without one the files
            // keep their old types, as Q4_1 and Q5_1 are unstable there
            new_type = ft({ FT(Q4_0) }) ? GGML_TYPE_Q4_1 : GGML_TYPE_Q5_1;
        }
    } else if (role == ROLE_ATTN_OUTPUT) {
        if (falcon) {
            if (ft({ FT(Q3_K_L) })) {
                new_type = GGML_TYPE_Q4_K;
            }
        } else if (expert8) {
            if (ft({ FT(Q2_K), FT(IQ3_XS), FT(IQ3_XXS), FT(Q3_K_S), FT(Q3_K_M), FT(IQ4_NL), FT(Q4_K_S), FT(Q4_K_M),
                     FT(IQ3_S), FT(IQ3_M), FT(IQ4_XS) })) {
                new_type = GGML_TYPE_Q5_K;
            }
        } else if (ft({ FT(Q2_K) })) {
            new_type = GGML_TYPE_Q3_K;
        } else if (ft({ FT(IQ3_XXS) })) {
            new_type = GGML_TYPE_IQ3_S;
        } else if (ft({ FT(Q3_K_M), FT(IQ3_M) })) {
            new_type = GGML_TYPE_Q4_K;
        } else if (ft({ FT(Q3_K_L) })) {
            new_type = GGML_TYPE_Q5_K;
        }
    } else if (role == ROLE_FFN_GATE || role == ROLE_FFN_UP) {
        const bool gate    = role == ROLE_FFN_GATE;
        const int  n_layer = gate ? qs.n_ffn_gate : qs.n_ffn_up;
        const int  i_layer = layer_of((gate ? qs.i_ffn_gate : qs.i_ffn_up)++, n_layer);
        if (iq3_mid && i_layer >= n_layer/8 && i_layer < 7*n_layer/8) {
            new_type = GGML_TYPE_IQ3_XXS;
        }
    }

    // raon1_mini: the dense attention projections and the shared expert lose most at low bits, so they get a floor;
    // it comes after the counters above so that the rest of the mixture stays as it is
    if (arch == LLM_ARCH_RAON1_MINI && ggml_is_quantized(new_type)) {
        const bool k_4_5 = ft({ FT(Q4_K_S), FT(Q4_K_M), FT(Q5_K_S), FT(Q5_K_M) });
        const bool low   = ft({ FT(IQ4_XS), FT(IQ4_NL), FT(Q3_K_S), FT(Q3_K_M), FT(Q3_K_L), FT(IQ3_XXS), FT(IQ3_XS), FT(IQ3_S), FT(IQ3_M),
                                FT(Q2_K), FT(Q2_K_S), FT(IQ2_XXS), FT(IQ2_XS), FT(IQ2_S), FT(IQ2_M), FT(IQ1_S), FT(IQ1_M) });

        ggml_type floor_type = GGML_TYPE_COUNT;
        if (role == ROLE_ATTN_OUTPUT || role == ROLE_ATTN_GATE) {
            floor_type = k_4_5 ? GGML_TYPE_Q8_0 : low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        } else if (has_any(name, { "attn_q_a.weight", "attn_q_b.weight", "attn_k_b.weight", "attn_kv_a_mqa.weight", "attn_v_b.weight", "_shexp.weight" })) {
            floor_type = k_4_5 || low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        } else if (is_in(role, { ROLE_ATTN_Q, ROLE_ATTN_K, ROLE_ATTN_V }) || has_any(name, { "ssm_g.weight" })) {
            floor_type = k_4_5 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        }
        if (floor_type != GGML_TYPE_COUNT && bits_per_weight(new_type) < bits_per_weight(floor_type)) {
            new_type = floor_type;
        }
    }

    return new_type;
}

static ggml_type llama_tensor_get_type(quantize_state_impl & qs, llama_ftype ftype, const ggml_tensor * tensor, ggml_type default_type, const tensor_metadata & tm) {
    const auto * params = qs.params;

    // with a size target the types are chosen later, by target_bpw_type()
    if (params->target_bpw != -1.0f || params->target_size != -1 || !tensor_allows_quantization(params, qs.model.arch, tensor)) {
        return tensor->type;
    }

    const ggml_type manual_type = qs.type_override(tensor->name);

    if (params->token_embedding_type < GGML_TYPE_COUNT && tm.role == ROLE_TOKEN_EMBD) {
        // per_layer_token_embd is a large table of its own: a tt_overrides pattern that names it wins
        if (manual_type == GGML_TYPE_COUNT || std::strcmp(tensor->name, "per_layer_token_embd.weight") != 0) {
            return params->token_embedding_type;
        }
    }
    if (params->output_tensor_type < GGML_TYPE_COUNT && tm.role == ROLE_OUTPUT) {
        return params->output_tensor_type;
    }
    if (!ggml_is_quantized(default_type)) {
        return default_type;
    }

    ggml_type new_type = default_type;
    if (manual_type != GGML_TYPE_COUNT) {
        if (manual_type != new_type) {
            LLAMA_LOG_WARN("%s: %-36s - applying manual override: %s -> %s\n",
                __func__, tensor->name, ggml_type_name(new_type), ggml_type_name(manual_type));
            new_type = manual_type;
        }
    } else if (!params->pure) {
        new_type = llama_tensor_get_type_impl(qs, new_type, tensor, ftype, tm.role);
    }

    return tensor_type_fallback(qs, tensor, new_type);
}

// Quantizes nrows rows of n_per_row values, which start at row first_row of the tensor, and returns the bytes written.
// A call of ggml_quantize_chunk() stays inside one expert (nrows_per_expert rows), as each expert has its own slice of
// the imatrix; with several threads it takes at most chunk_size values.
static size_t llama_tensor_quantize_impl(ggml_type new_type, const float * f32_data, void * new_data, int64_t chunk_size,
        int64_t first_row, int64_t nrows, int64_t nrows_per_expert, int64_t n_per_row, const float * imatrix, int nthread) {
    const size_t  row_size        = ggml_row_size(new_type, n_per_row);
    const int64_t nrows_per_chunk = nthread < 2 ? nrows : chunk_size / n_per_row;

    std::mutex mutex;
    int64_t next_row = 0;
    size_t  new_size = 0;
    bool    valid    = true;

    const auto compute = [&] {
        size_t local_size = 0;
        while (true) {
            int64_t row, count;
            {
                std::lock_guard<std::mutex> lock(mutex);
                row = next_row;
                if (row >= nrows) {
                    new_size += local_size;
                    return;
                }
                const int64_t in_expert = (first_row + row) % nrows_per_expert;
                count = std::min({ nrows - row, nrows_per_chunk, nrows_per_expert - in_expert });
                next_row += count;
            }

            const float * weights = imatrix ? imatrix + (first_row + row) / nrows_per_expert * n_per_row : nullptr;
            void * dst = (char *) new_data + row * row_size;
            const size_t size = ggml_quantize_chunk(new_type, f32_data + row * n_per_row, dst, 0, count, n_per_row, weights);
            local_size += size;

            if (!ggml_validate_row_data(new_type, dst, size)) {
                std::lock_guard<std::mutex> lock(mutex);
                valid = false;
                return;
            }
        }
    };

    std::vector<std::thread> workers;
    for (int i = 1; i < nthread; i++) {
        workers.emplace_back(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
    if (!valid) {
        throw std::runtime_error("quantized data validation failed");
    }

    return new_size;
}

//
// Types for a target size: target_bpw_type() measures on a sample of rows what every candidate type costs each tensor
// in error, and then spends a byte budget where it removes the most error.
//

static const char * const BPW_FUNC = "target_bpw_type"; // prefix of the log lines and of the errors

static constexpr ggml_type bpw_types[] = {
    GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16,
};

static constexpr double   BPW_EPS         = 1e-12;
static constexpr double   BPW_INF         = std::numeric_limits<double>::infinity();
static constexpr uint64_t BPW_STATE_MAGIC = 0x4250572d5632; // "BPW-V2"
static constexpr uint64_t BPW_HASH_MAGIC  = 0xeabada55cafed00d;
static constexpr float    BPW_BOOST_TAPER = 2.2f; // below this bpw a boost starves the other tensors

struct bpw_candidate {
    ggml_type type  = GGML_TYPE_COUNT;
    float     bpw   = 0.0f;
    size_t    bytes = 0;
    double    error = 0.0;
};

struct bpw_tensor {
    weight_ptr w = nullptr;
    std::vector<bpw_candidate> candidates; // by size, each one with less error than the one before
    int    choice     = -1;
    float  min_bpw    = 0.0f;
    float  max_bpw    = 0.0f;
    size_t n_elements = 0;
    float  boost      = 1.0f; // > 1: the tensor is preferred when the budget is spent

    const char * name() const { return ggml_get_name(w->tensor); }

    const bpw_candidate & chosen() const { return candidates[choice]; }

    // the index of the candidate of this type, which is added with an unknown error if there is none
    int candidate_of(ggml_type type);
};

static size_t tensor_bytes_as(const ggml_tensor * t, ggml_type type) {
    return (size_t) ggml_nrows(t) * ggml_row_size(type, t->ne[0]);
}

static double tensor_bpw_as(const ggml_tensor * t, ggml_type type) {
    return (double) tensor_bytes_as(t, type) * 8.0 / (double) ggml_nelements(t);
}

static bool type_fits(const ggml_tensor * t, ggml_type type) {
    const int64_t block_size = ggml_blck_size(type);
    return block_size <= 1 || t->ne[0] % block_size == 0;
}

static ggml_type fitting_type(const ggml_tensor * t, ggml_type type) {
    if (type_fits(t, type)) {
        return type;
    }
    const ggml_type fallback = fallback_type_for(type);
    return fallback != GGML_TYPE_COUNT && type_fits(t, fallback) ? fallback : GGML_TYPE_F16;
}

int bpw_tensor::candidate_of(ggml_type type) {
    for (size_t j = 0; j < candidates.size(); ++j) {
        if (candidates[j].type == type) {
            return (int) j;
        }
    }
    bpw_candidate c;
    c.type  = type;
    c.bpw   = (float) tensor_bpw_as(w->tensor, type);
    c.bytes = tensor_bytes_as(w->tensor, type);
    c.error = std::numeric_limits<float>::quiet_NaN();
    candidates.push_back(c);
    return (int) candidates.size() - 1;
}

// djb2, chained through h; never returns 0
static uint64_t djb2_hash(const void * data, size_t n, uint64_t h = 5381) {
    for (size_t i = 0; i < n; ++i) {
        h = h * 33 + ((const uint8_t *) data)[i];
    }
    return h ? h : BPW_HASH_MAGIC;
}

static bool is_angle_sensitive(const std::string & name) {
    return has_any(name, { "attn_q.weight", "attn_k.weight", "attn_qkv.weight", "attn_q_a.weight", "attn_q_b.weight" });
}

template <typename T>
static void write_pod(std::ostream & out, const T & value) {
    out.write((const char *) &value, sizeof(value));
}

template <typename T>
static void read_pod(std::istream & in, T & value) {
    in.read((char *) &value, sizeof(value));
}

// mean without the lowest and the highest 1% of the values; reorders v
static double trimmed_mean(std::vector<double> & v) {
    const size_t n = v.size();
    if (n == 0) {
        return 0.0;
    }
    if (n < 100) {
        return std::accumulate(v.begin(), v.end(), 0.0) / (double) n;
    }
    const size_t k = (size_t) ((double) n * 0.01);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    std::nth_element(v.begin() + k, v.end() - k, v.end());
    return std::accumulate(v.begin() + k, v.end() - k, 0.0) / std::max(1.0, (double) (n - 2*k));
}

static const std::vector<float> * find_side_data(const side_data * data, const std::string & name) {
    if (!data) {
        return nullptr;
    }
    const auto it = data->find(name);
    return it == data->end() ? nullptr : &it->second;
}

// What the side data (values, activations) of a tensor has to be: one slice of n_per_row values for each of its
// ne2 matrices. A single slice is repeated in storage; another size is no side data.
static const float * broadcast_side_data(const side_data * data, const std::string & name, int64_t ne2, int64_t n_per_row,
        std::vector<float> & storage, bool & mismatch) {
    const std::vector<float> * found = find_side_data(data, name);
    if (!found) {
        return nullptr;
    }
    const std::vector<float> & v = *found;
    if (v.size() == (size_t) ne2 * n_per_row) {
        return v.data();
    }
    if (v.size() != (size_t) n_per_row) {
        mismatch = true;
        return nullptr;
    }
    storage.clear();
    for (int64_t s = 0; s < ne2; ++s) {
        storage.insert(storage.end(), v.begin(), v.end());
    }
    return storage.data();
}

// sigma_1 / sigma_20 of the rows of a sample (m rows of n values), each scaled to unit length, estimated with a
// randomized SVD (Halko, Martinsson, Tropp: https://arxiv.org/abs/0909.4061); infinite when it cannot be told
static float sample_condition_number(const std::vector<float> & sample, const int64_t n, const int64_t m) {
    constexpr int64_t rank     = 25;
    constexpr int64_t k        = 20;
    constexpr float   eps_norm = 1e-8f;
    constexpr float   eps_eig  = BPW_EPS;
    constexpr float   unknown  = std::numeric_limits<float>::infinity();

    if (m < 1 || n < 1) {
        return unknown;
    }

    std::vector<float> a;
    a.reserve((size_t) m * n);
    for (int64_t r = 0; r < m; ++r) {
        const float * row = sample.data() + r * n;
        double sq = 0.0;
        int64_t j = 0;
        for (; j < n && std::isfinite(row[j]); ++j) {
            sq += (double) row[j] * (double) row[j];
        }
        const float length = std::sqrt((float) sq);
        if (j < n || length <= eps_norm) {
            continue;
        }
        const float scale = 1.0f / length;
        for (j = 0; j < n; ++j) {
            a.push_back(row[j] * scale);
        }
    }

    const int64_t vm = (int64_t) a.size() / n;
    if (vm < 2) {
        return unknown;
    }

    // X * B, or X^T * B when transposed: X is rows_x x cols_x, B has cols_b columns
    const auto product = [](const std::vector<float> & x, int64_t rows_x, int64_t cols_x, bool transposed, const std::vector<float> & b, int64_t cols_b) {
        const int64_t rows = transposed ? cols_x : rows_x;
        const int64_t len  = transposed ? rows_x : cols_x;
        std::vector<float> c((size_t) rows * cols_b, 0.0f);
        for (int64_t i = 0; i < rows; ++i) {
            float * c_row = c.data() + i * cols_b;
            for (int64_t l = 0; l < len; ++l) {
                const float x_il = transposed ? x[l * cols_x + i] : x[i * cols_x + l];
                if (x_il == 0.0f) {
                    continue;
                }
                const float * b_row = b.data() + l * cols_b;
                for (int64_t j = 0; j < cols_b; ++j) {
                    c_row[j] += x_il * b_row[j];
                }
            }
        }
        return c;
    };

    // the columns of Y (rows x cols) made orthonormal by modified Gram-Schmidt; a dependent column becomes zero
    const auto orthonormal = [&](const std::vector<float> & y, int64_t rows, int64_t cols) {
        std::vector<float> q((size_t) rows * cols, 0.0f);
        std::vector<float> v(rows);
        for (int64_t j = 0; j < cols; ++j) {
            for (int64_t i = 0; i < rows; ++i) {
                v[i] = y[i * cols + j];
            }
            for (int64_t p = 0; p < j; ++p) {
                double dot = 0.0;
                for (int64_t i = 0; i < rows; ++i) {
                    dot += (double) v[i] * (double) q[i * cols + p];
                }
                for (int64_t i = 0; i < rows; ++i) {
                    v[i] -= (float) dot * q[i * cols + p];
                }
            }
            double sq = 0.0;
            for (int64_t i = 0; i < rows; ++i) {
                sq += (double) v[i] * (double) v[i];
            }
            const float length = std::sqrt((float) sq);
            if (length > eps_norm) {
                for (int64_t i = 0; i < rows; ++i) {
                    q[i * cols + j] = v[i] * (1.0f / length);
                }
            }
        }
        return q;
    };

    // G[i][j] = sum over l of x(i, l) * x(j, l), where x(i, l) is x[i * step_i + l * step_l]
    const auto gram = [](const std::vector<float> & x, int64_t dim, int64_t len, int64_t step_i, int64_t step_l) {
        std::vector<float> g((size_t) dim * dim);
        for (int64_t i = 0; i < dim; ++i) {
            for (int64_t j = i; j < dim; ++j) {
                double sum = 0.0;
                for (int64_t l = 0; l < len; ++l) {
                    sum += (double) x[i * step_i + l * step_l] * (double) x[j * step_i + l * step_l];
                }
                g[i * dim + j] = g[j * dim + i] = (float) sum;
            }
        }
        return g;
    };

    // sqrt(largest / k-th largest eigenvalue) of the symmetric matrix g, which Jacobi rotations make diagonal in place
    const auto condition = [&](std::vector<float> & g, int64_t dim) {
        for (int sweep = 0; sweep < 20; ++sweep) {
            bool converged = true;
            for (int64_t p = 0; p < dim - 1; ++p) {
                for (int64_t q = p + 1; q < dim; ++q) {
                    const float g_pq = g[p * dim + q];
                    if (std::abs(g_pq) <= eps_eig) {
                        continue;
                    }
                    converged = false;

                    const float g_pp = g[p * dim + p];
                    const float g_qq = g[q * dim + q];
                    const float tau  = (g_qq - g_pp) / (2.0f * g_pq);
                    const float root = std::sqrt(1.0f + tau * tau);
                    const float t    = tau >= 0.0f ? 1.0f / (tau + root) : -1.0f / (-tau + root);
                    const float c    = 1.0f / std::sqrt(1.0f + t * t);
                    const float s    = c * t;

                    g[p * dim + p] = g_pp - t * g_pq;
                    g[q * dim + q] = g_qq + t * g_pq;
                    g[p * dim + q] = g[q * dim + p] = 0.0f;

                    for (int64_t r = 0; r < dim; ++r) {
                        if (r != p && r != q) {
                            const float g_rp = g[r * dim + p];
                            const float g_rq = g[r * dim + q];
                            g[r * dim + p] = g[p * dim + r] = c * g_rp - s * g_rq;
                            g[r * dim + q] = g[q * dim + r] = s * g_rp + c * g_rq;
                        }
                    }
                }
            }
            if (converged) {
                break;
            }
        }

        if (dim < k) {
            return unknown;
        }
        std::vector<float> eigenvalues(dim);
        for (int64_t i = 0; i < dim; ++i) {
            eigenvalues[i] = g[i * dim + i];
        }
        std::sort(eigenvalues.begin(), eigenvalues.end(), std::greater<float>());

        const float sigma_max = std::sqrt(std::max(0.0f, eigenvalues[0]));
        const float sigma_min = std::sqrt(std::max(0.0f, eigenvalues[k - 1]));
        return sigma_min <= eps_eig ? unknown : sigma_max / sigma_min;
    };

    const bool direct     = vm >= rank;
    const bool transposed = !direct && n >= rank;

    if (!direct && !transposed) {
        auto g = vm <= n ? gram(a, vm, n, n, 1) : gram(a, n, vm, 1, n);
        return condition(g, std::min(vm, n));
    }

    // a fixed seed for a shape, so that a tensor always gets the same estimate
    std::mt19937 rng((uint64_t) (n * 0x9E3779B97F4A7C15ULL + vm * 0xBF58476D1CE4E5B9ULL));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    std::vector<float> omega((size_t) (direct ? n : vm) * rank);
    for (auto & v : omega) {
        v = normal(rng);
    }
    const auto y0 = product(a, vm, n, transposed,  omega, rank);
    const auto z  = product(a, vm, n, !transposed, y0,    rank);
    const auto y1 = product(a, vm, n, transposed,  z,     rank);

    std::vector<float> b; // Q^T * A (rank x n), or Q^T * A^T (rank x vm)
    int64_t b_cols;
    if (direct) {
        b_cols = n;
        b = product(orthonormal(y1, vm, rank), vm, rank, true, a, n);
    } else {
        b_cols = vm;
        const auto q = orthonormal(y1, n, rank);
        b.resize((size_t) rank * vm);
        for (int64_t j = 0; j < rank; ++j) {
            for (int64_t r = 0; r < vm; ++r) {
                double sum = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    sum += (double) q[i * rank + j] * (double) a[r * n + i];
                }
                b[j * vm + r] = (float) sum;
            }
        }
    }

    auto g = gram(b, rank, b_cols, b_cols, 1);
    return condition(g, rank);
}

struct bpw_search {
    llama_model_loader             & ml;
    quantize_state_impl            & qs;
    const std::vector<weight_ptr>  & tensors;
    const std::map<int, std::string> & mapped; // of remap_layer()
    const side_data * values;      // imatrix
    const side_data * activations;
    const side_data * statistics;
    const std::vector<std::string> * stats_schema;
    const std::unordered_map<std::string, ggml_type> * locked; // types the user fixed, which the search keeps
    int nthread;

    const llama_model_quantize_params * params = qs.params;

    bool       interrupted = false;
    std::mutex interrupt_mutex{};

    uint64_t    model_id = 0; // of the metadata, the side data and the pruned layers: what a checkpoint is valid for
    std::string checkpoint_file{};

    std::unordered_map<std::string, bpw_tensor> checkpoint{}; // by tensor name
    std::unordered_map<std::string, float>      cnif{};       // error factor by imatrix name, 1 when absent

    std::vector<bpw_tensor> free_tensors{}; // the ones the budget is spent on
    std::vector<bpw_tensor> pinned{};       // the ones whose choice is final

    struct scratch {
        std::vector<no_init<uint8_t>> data;
        std::vector<float>   sample, smoothed, values, activations, capped, dequantized;
        std::vector<uint8_t> quantized;
        std::vector<double>  row_norms, errors;
    };

    bool poll_interrupt() {
        if (!params->abort_callback) {
            return false;
        }
        std::lock_guard<std::mutex> lock(interrupt_mutex);
        interrupted = interrupted || params->abort_callback(params->abort_callback_data);
        return interrupted;
    }

    bool can_quantize(const ggml_tensor * t) const {
        const int n_dims = ggml_n_dims(t);
        return n_dims >= 2 && n_dims <= 3 && tensor_allows_quantization(params, qs.model.arch, t);
    }

    int n_workers() const {
        return std::max(1, std::min(nthread, (int) tensors.size()));
    }

    bool is_locked(const std::string & name) const {
        return locked && locked->count(name);
    }

    void init_model_id();
    void init_checkpoint_file();
    void save_checkpoint(const std::vector<bpw_tensor> & all) const;
    void load_checkpoint();
    void init_cnif();

    void add_fallback_candidate(bpw_tensor & tn) const;
    double quant_error(const ggml_tensor * t, ggml_type type, const std::vector<float> & sample, const std::vector<int64_t> & rows_sample,
            const float * vals, const float * vals_capped, const float * acts, bool use_wce, scratch & sc) const;
    std::optional<bpw_tensor> measure(weight_ptr tw, scratch & sc, std::mutex & loader_mutex, std::mutex & log_mutex);
    std::vector<bpw_tensor> measure_all();

    void auction(size_t budget);
    void cap_dense_ffn_down(size_t budget);
    void cap_expert_ffn_down(size_t budget);
    std::unordered_map<std::string, ggml_type> mix() const;
    std::unordered_map<std::string, ggml_type> run();
};

void bpw_search::init_model_id() {
    std::vector<uint8_t> meta(gguf_get_meta_size(ml.metadata));
    gguf_get_meta_data(ml.metadata, meta.data());

    uint64_t h = djb2_hash(meta.data(), meta.size());
    const auto add = [&h](const void * data, size_t n) {
        h = djb2_hash(data, n, h);
    };
    const auto add_size = [&](uint64_t n) {
        add(&n, sizeof(n));
    };
    const auto add_string = [&](const std::string & s) {
        add_size(s.size());
        add(s.data(), s.size());
    };
    const auto add_flag = [&](uint8_t present) {
        add(&present, sizeof(present));
    };

    for (const side_data * data : { values, activations, statistics }) {
        add_flag(data != nullptr);
        if (!data) {
            continue;
        }
        std::map<std::string, const std::vector<float> *> sorted;
        for (const auto & [name, v] : *data) {
            sorted[name] = &v;
        }
        add_size(sorted.size());
        for (const auto & [name, v] : sorted) {
            add_string(name);
            add_size(v->size());
            add(v->data(), v->size() * sizeof(float));
        }
    }

    add_flag(stats_schema != nullptr);
    if (stats_schema) {
        add_size(stats_schema->size());
        for (const auto & name : *stats_schema) {
            add_string(name);
        }
    }

    for (const auto & [blk, id] : mapped) {
        const int32_t b = blk;
        add(&b, sizeof(b));
        add_string(id);
    }

    model_id = h;
}

// <model name or architecture>-<model id>.bpw_state, or params->state_file when that is not empty. With a state
// file asked for, throws unless the file can be read or, when it does not exist, created.
void bpw_search::init_checkpoint_file() {
    std::string name;
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);
    name.erase(0, name.find_last_of('/') + 1);
    std::replace(name.begin(), name.end(), ' ', '_');

    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016" PRIx64, model_id);
    checkpoint_file = (name.empty() ? ml.arch_name : name) + "-" + hex + ".bpw_state";

    if (!params->state_file) {
        return;
    }
    if (params->state_file[0] != '\0') {
        checkpoint_file = params->state_file;
    }

    const char * fname = checkpoint_file.c_str();
    const auto fail = [&](int err) {
        throw std::runtime_error(format("%s: failed to open %s: %s\n", BPW_FUNC, fname, std::strerror(err)));
    };

    FILE * f = std::fopen(fname, "rb");
    if (!f && errno == ENOENT) {
        f = std::fopen(fname, "wbx");
        if (!f) {
            fail(errno);
        }
        std::fclose(f);
        if (std::remove(fname) != 0) {
            LLAMA_LOG_WARN("%s: failed to remove %s: %s\n", BPW_FUNC, fname, std::strerror(errno));
        }
        return;
    }

    const bool readable = f && (std::fgetc(f) != EOF || !std::ferror(f));
    const int err = errno;
    if (f) {
        std::fclose(f);
    }
    if (!readable) {
        fail(err);
    }
}

// Layout: magic, model id, number of tensors (u64 each); for a tensor the length of its name (u32), the name, the
// number of candidates (u64), choice (i32), min_bpw, max_bpw (f32), n_elements (u64); for a candidate type (i32),
// bpw (f32), bytes (u64), error (f64).
void bpw_search::save_checkpoint(const std::vector<bpw_tensor> & all) const {
    const std::string tmp = checkpoint_file + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        LLAMA_LOG_WARN("\n\t%s: failed to save progress to %s (open error)\n", BPW_FUNC, tmp.c_str());
        return;
    }

    write_pod(out, BPW_STATE_MAGIC);
    write_pod(out, model_id);
    write_pod(out, (uint64_t) all.size());
    for (const auto & tn : all) {
        const std::string name = tn.name();
        write_pod(out, (uint32_t) name.size());
        out.write(name.data(), name.size());
        write_pod(out, (uint64_t) tn.candidates.size());
        write_pod(out, tn.choice);
        write_pod(out, tn.min_bpw);
        write_pod(out, tn.max_bpw);
        write_pod(out, (uint64_t) tn.n_elements);
        for (const auto & c : tn.candidates) {
            write_pod(out, (int32_t) c.type);
            write_pod(out, c.bpw);
            write_pod(out, (uint64_t) c.bytes);
            write_pod(out, c.error);
        }
    }

    const bool failed = out.fail();
    out.close();
    if (failed || out.fail()) {
        std::remove(tmp.c_str());
        LLAMA_LOG_WARN("\n\t%s: failed to save progress to %s (write error)\n", BPW_FUNC, tmp.c_str());
        return;
    }

    std::remove(checkpoint_file.c_str());
    if (std::rename(tmp.c_str(), checkpoint_file.c_str()) != 0) {
        LLAMA_LOG_WARN("\n\t%s: failed to save progress to %s (rename error), kept in %s\n", BPW_FUNC, checkpoint_file.c_str(), tmp.c_str());
        return;
    }

    LLAMA_LOG_INFO("\t%s: saved target progress for %zu tensors to %s\n", BPW_FUNC, all.size(), checkpoint_file.c_str());
}

void bpw_search::load_checkpoint() {
    std::ifstream in(checkpoint_file, std::ios::binary);
    if (!in) {
        return;
    }
    const auto ignore = [](const char * why) {
        LLAMA_LOG_WARN("%s: %s\n", BPW_FUNC, why);
    };

    uint64_t magic = 0, id = 0, n = 0;
    read_pod(in, magic);
    read_pod(in, id);
    if (id != model_id) {
        return ignore("state file does not match this model, imatrix or pruned layers, ignoring");
    }
    if (magic != BPW_STATE_MAGIC) {
        return ignore("invalid state file, ignoring");
    }

    std::unordered_map<std::string, bpw_tensor> loaded;
    read_pod(in, n);
    for (uint64_t i = 0; i < n && in.good(); ++i) {
        uint32_t len = 0;
        read_pod(in, len);
        if (len >= GGML_MAX_NAME) {
            return ignore("state file name length exceeds limits, ignoring");
        }
        std::string name(len, '\0');
        in.read(name.data(), len);

        uint64_t n_candidates = 0, n_elements = 0;
        read_pod(in, n_candidates);
        if (!in.good()) {
            break;
        }
        if (n_candidates == 0 || n_candidates > std::size(bpw_types)) {
            return ignore("candidate count out of range, ignoring state file");
        }

        bpw_tensor tn;
        read_pod(in, tn.choice);
        read_pod(in, tn.min_bpw);
        read_pod(in, tn.max_bpw);
        read_pod(in, n_elements);
        tn.n_elements = n_elements;

        tn.candidates.resize(n_candidates);
        for (auto & c : tn.candidates) {
            int32_t  type  = 0;
            uint64_t bytes = 0;
            read_pod(in, type);
            if (!in.good()) {
                break;
            }
            if (std::find(std::begin(bpw_types), std::end(bpw_types), type) == std::end(bpw_types)) {
                return ignore("candidate type is not in the selection pool, ignoring state file");
            }
            c.type = (ggml_type) type;
            read_pod(in, c.bpw);
            read_pod(in, bytes);
            read_pod(in, c.error);
            c.bytes = bytes;
        }

        loaded.emplace(std::move(name), std::move(tn));
    }

    if (!in.good()) {
        return ignore("state file truncated or read error, ignoring");
    }

    LLAMA_LOG_INFO("\t%s: using %s (data for %zu tensors loaded)\n", BPW_FUNC, checkpoint_file.c_str(), loaded.size());
    checkpoint = std::move(loaded);
}

// The Centered-Normalized Importance Factor of the tensors that have statistics: exp(beta * x), where x in [-1, 1]
// says how far the score of a tensor (concentrated, dense and fragile activations score high) lies from the median
// of its pool. Needs the statistics sum_sq, h_norm, l2_dist, cossim and pearson in the schema.
void bpw_search::init_cnif() {
    if (!statistics || statistics->empty()) {
        return;
    }

    enum { ENERGY, H_NORM, L2_DIST, COSSIM, PCC, N_STATS };
    const char * const stat_names[N_STATS] = { "sum_sq", "h_norm", "l2_dist", "cossim", "pearson" };
    static const std::vector<std::string> no_schema;
    const auto & schema = stats_schema ? *stats_schema : no_schema;
    size_t stat_pos[N_STATS];
    size_t min_stats = 0;
    for (int i = 0; i < N_STATS; ++i) {
        const auto it = std::find(schema.begin(), schema.end(), stat_names[i]);
        if (it == schema.end()) {
            LLAMA_LOG_WARN("%s: statistics have no %s metric, skipping CNIF; model quality may be compromised\n", BPW_FUNC, stat_names[i]);
            return;
        }
        stat_pos[i] = it - schema.begin();
        min_stats   = std::max(min_stats, stat_pos[i] + 1);
    }

    using scores_t = std::vector<std::pair<float, std::string>>; // sorted by score, then name

    const auto by_rank = [&](const scores_t & scores, float beta) {
        if (scores.size() == 1) {
            cnif[scores[0].second] = 1.0f;
            return;
        }
        for (size_t i = 0, j; i < scores.size(); i = j) {
            for (j = i + 1; j < scores.size() && std::abs(scores[j].first - scores[i].first) <= 1e-6f; ++j) {}

            const float p     = 0.5f * (float) (i + j - 1) / (float) (scores.size() - 1);
            const float scale = std::exp(beta * (2.0f * p - 1.0f));
            for (size_t l = i; l < j; ++l) {
                cnif[scores[l].second] = scale;
            }
        }
    };

    const auto median = [](const std::vector<float> & sorted) {
        const size_t mid = sorted.size() / 2;
        return sorted.size() % 2 ? sorted[mid] : 0.5f * (sorted[mid - 1] + sorted[mid]);
    };

    const auto assign = [&](scores_t & scores, float beta) {
        std::sort(scores.begin(), scores.end());

        float med = 0.0f, mad = 0.0f;
        if (scores.size() >= 8) {
            std::vector<float> v;
            for (const auto & s : scores) {
                v.push_back(s.first);
            }
            med = median(v);
            for (auto & x : v) {
                x = std::abs(x - med);
            }
            std::sort(v.begin(), v.end());
            mad = median(v);
        }
        if (mad <= 1e-6f) {
            by_rank(scores, beta);
            return;
        }

        const float inv_scale = 1.0f / (1.4826f * mad + 1e-6f); // 1.4826 * MAD estimates sigma of a normal distribution
        for (const auto & [score, name] : scores) {
            const float z = std::clamp((score - med) * inv_scale, -4.0f, 4.0f);
            cnif[name] = std::exp(beta * std::tanh(0.8f * z));
        }
    };

    const auto corr_error = [](float x) {
        return std::isfinite(x) ? 1.0f - std::abs(std::clamp(x, -1.0f, 1.0f)) : 0.0f;
    };
    const auto non_negative = [](float x) {
        return std::isfinite(x) ? std::max(0.0f, x) : 0.0f;
    };
    const auto has_side_data = [](const side_data * data, const std::string & name, const ggml_tensor * t) {
        const std::vector<float> * v = find_side_data(data, name);
        return v && (v->size() == (size_t) t->ne[0] || v->size() == (size_t) t->ne[0] * (size_t) std::max<int64_t>(1, t->ne[2]));
    };

    scores_t mse_scores, wce_scores;
    for (const auto * tw : tensors) {
        const ggml_tensor * t = tw->tensor;
        // the embeddings and the output have no layer before them to compare with: they stay out, at factor 1
        if (!can_quantize(t) || tensor_name_match_token_embd(t->name) || tensor_name_match_output_weight(t->name)) {
            continue;
        }
        const std::string name = remap_imatrix(t->name, mapped);
        const auto it = statistics->find(name);
        if (it == statistics->end() || it->second.size() < min_stats) {
            continue;
        }
        const auto & ts = it->second;

        const float h_norm        = std::isfinite(ts[stat_pos[H_NORM]]) ? std::clamp(ts[stat_pos[H_NORM]], 0.0f, 100.0f) : 100.0f;
        const float concentration = 1.0f - h_norm / 100.0f;
        const float rel_l2        = non_negative(ts[stat_pos[L2_DIST]]) / (std::sqrt(non_negative(ts[stat_pos[ENERGY]])) + BPW_EPS);
        const float density       = rel_l2 / (1.0f + rel_l2);
        const float fragility     = 0.5f * (corr_error(ts[stat_pos[COSSIM]]) + corr_error(ts[stat_pos[PCC]]));

        if (has_side_data(values, name, t) && has_side_data(activations, name, t) && is_angle_sensitive(name)) {
            wce_scores.emplace_back(0.75f * concentration + 0.15f * density + 0.10f * fragility, name);
        } else {
            mse_scores.emplace_back(0.40f * concentration + 0.35f * density + 0.25f * fragility, name);
        }
    }

    if (!mse_scores.empty()) {
        assign(mse_scores, 0.40f);
    }
    if (!wce_scores.empty()) {
        assign(wce_scores, 0.25f);
    }
}

// the tensor keeps its type when no candidate is left, which only a locked tensor may with types excluded
void bpw_search::add_fallback_candidate(bpw_tensor & tn) const {
    const ggml_tensor * t = tn.w->tensor;
    if (qs.has_ignored_types && !is_locked(t->name)) {
        throw std::runtime_error(format("%s: tensor '%s' has %zu quant type candidates left after --target-exclude\n", BPW_FUNC, t->name, tn.candidates.size()));
    }
    bpw_candidate c;
    c.type  = t->type;
    c.bytes = ggml_nbytes(t);
    c.bpw   = c.bytes * 8.0f / tn.n_elements;
    tn.candidates.push_back(c);
}

// The error of the sampled rows after a round trip through type, summed over the slices and scaled from the rows
// sampled of a slice to its rows: 1 - cosine weighted by vals_capped (use_wce), or else the squared error weighted
// by vals_capped and, with acts, the squared bias, relative to sc.row_norms and averaged without outliers.
// vals weights the quantization itself.
double bpw_search::quant_error(const ggml_tensor * t, ggml_type type, const std::vector<float> & sample, const std::vector<int64_t> & rows_sample,
        const float * vals, const float * vals_capped, const float * acts, bool use_wce, scratch & sc) const {
    const int64_t n = t->ne[0];
    if (n <= 0 || sample.size() < (size_t) n) {
        return 0.0;
    }

    const auto to_float = ggml_get_type_traits(type)->to_float;
    if (!to_float) {
        return BPW_INF;
    }

    sc.quantized.resize(std::max(sc.quantized.size(), ggml_row_size(type, n) + 256));
    sc.dequantized.resize(std::max(sc.dequantized.size(), (size_t) n));
    float * y = sc.dequantized.data();

    const bool biased = vals && acts;
    const float * x = sample.data();
    const double * norm = sc.row_norms.data();
    double total = 0.0;

    for (size_t s = 0; s < rows_sample.size(); ++s) {
        const int64_t rs = rows_sample[s];
        if (rs == 0) {
            continue;
        }
        const float * v  = vals ? vals + s * n : nullptr;
        const float * vw = vals ? vals_capped + s * n : nullptr;
        const float * a  = acts ? acts + s * n : nullptr;

        sc.errors.clear();
        double slice_sum = 0.0;

        for (int64_t r = 0; r < rs; ++r, x += n, ++norm) {
            ggml_quantize_chunk(type, x, sc.quantized.data(), 0, 1, n, v);
            to_float(sc.quantized.data(), y, n);

            if (use_wce) {
                double dot = 0.0, ny = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    const double w  = std::max(0.0f, vw[j]);
                    const double yj = y[j];
                    const double yw = yj * w;
                    dot += (double) x[j] * yw;
                    ny  += yj * yw;
                }

                const double nx   = *norm;
                const double prod = nx * ny;
                double cos_sim;
                if (prod <= BPW_EPS) {
                    cos_sim = nx <= BPW_EPS && ny <= BPW_EPS ? 1.0 : 0.0;
                } else {
                    cos_sim = std::clamp(dot / std::sqrt(prod), -1.0, 1.0);
                }
                slice_sum += 1.0 - cos_sim;
            } else {
                double err = 0.0, bias = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    const double e = (double) y[j] - (double) x[j];
                    const double w = vw ? std::max(0.0f, vw[j]) : 1.0;
                    err += w * e * e;
                    if (biased) {
                        bias += (double) a[j] * e;
                    }
                }
                err += bias * bias;

                const double rel = *norm > BPW_EPS ? err / *norm : 0.0;
                sc.errors.push_back(std::isfinite(rel) ? rel : BPW_INF);
            }
        }

        const double slice_mean = use_wce ? slice_sum / (double) rs : trimmed_mean(sc.errors);
        total += slice_mean * (double) t->ne[1];
    }

    return total;
}

std::optional<bpw_tensor> bpw_search::measure(weight_ptr tw, scratch & sc, std::mutex & loader_mutex, std::mutex & log_mutex) {
    ggml_tensor * tensor = tw->tensor;
    const std::string name = ggml_get_name(tensor);
    if (poll_interrupt()) {
        return std::nullopt;
    }

    bpw_tensor tn;
    tn.w = tw;

    if (const auto it = checkpoint.find(name); it != checkpoint.end()) {
        const bpw_tensor & saved = it->second;
        tn.candidates = saved.candidates;
        tn.choice     = saved.choice;
        tn.min_bpw    = saved.min_bpw;
        tn.max_bpw    = saved.max_bpw;
        tn.n_elements = saved.n_elements ? saved.n_elements : (size_t) ggml_nelements(tensor);
        if (qs.has_ignored_types) {
            auto & cs = tn.candidates;
            cs.erase(std::remove_if(cs.begin(), cs.end(), [&](const bpw_candidate & c) {
                return c.type >= 0 && c.type < GGML_TYPE_COUNT && qs.ignored_types[c.type];
            }), cs.end());
            if (cs.empty()) {
                add_fallback_candidate(tn);
            }
            tn.choice = 0;
        }
        return tn;
    }

    {
        std::lock_guard<std::mutex> lock(log_mutex);
        LLAMA_LOG_INFO("\t%s: - processing tensor %45s \t(%12" PRId64 " elements)\n", BPW_FUNC, name.c_str(), ggml_nelements(tensor));
    }

    const std::string imatrix_name = remap_imatrix(name, mapped);

    const int64_t n_per_row = tensor->ne[0];
    const int64_t nrows     = tensor->ne[1];
    const int64_t ne2       = std::max<int64_t>(1, tensor->ne[2]);

    const size_t tensor_nbytes = ggml_nbytes(tensor);
    const size_t row_nbytes    = ggml_row_size(tensor->type, n_per_row);
    const size_t max_buf       = std::max<size_t>(1, (params->max_buf_size ? params->max_buf_size : LLAMA_QUANT_MAX_BUF_SIZE) / n_workers());
    const bool   stream_rows   = !ml.use_mmap && tensor_nbytes > max_buf;

    if (!ml.use_mmap && sc.data.size() < (stream_rows ? row_nbytes : tensor_nbytes)) {
        sc.data.resize(stream_rows ? row_nbytes : tensor_nbytes);
    }
    const uint8_t * whole = nullptr;
    if (!stream_rows) {
        std::lock_guard<std::mutex> lock(loader_mutex);
        whole = (const uint8_t *) ml.load_data_range(*tw, 0, tensor_nbytes, sc.data.data());
    }

    // rows to sample of a slice: a budget of values that grows with the rows, more of it when there are activations
    const bool    with_acts = activations != nullptr;
    const int64_t min_rows  = with_acts ? 512 : 256;
    int64_t rows_to_sample  = nrows;
    if (nrows > min_rows * 2) {
        const double budget = (with_acts ? 1.0 : 0.5) * 1024.0 * 1024.0 * std::clamp(std::sqrt(std::max(1.0, (double) nrows) / 4096.0), 0.5, 2.0);
        const int64_t wanted = std::llround(budget / ne2 / std::max<int64_t>(1, n_per_row));
        rows_to_sample = std::max(min_rows, std::min(wanted, std::min<int64_t>(nrows, 4096)));
    }

    // evenly spaced rows of every slice, from a start that depends on the name
    std::vector<int64_t> rows_sample(ne2, 0);
    sc.sample.clear();
    sc.sample.reserve((size_t) ne2 * rows_to_sample * n_per_row);
    {
        const ggml_type src_type = tensor->type;
        const auto to_float = ggml_get_type_traits(src_type)->to_float;
        const int64_t limit  = std::max<int64_t>(1, std::min(nrows, rows_to_sample));
        const double  stride = (double) nrows / limit;

        for (int64_t slice = 0; slice < ne2; ++slice) {
            std::mt19937 rng(djb2_hash(name.data(), name.size()) ^ BPW_HASH_MAGIC ^ slice);
            const int64_t offset = stride > 1.0 ? std::uniform_int_distribution<int64_t>(0, (int64_t) stride - 1)(rng) : 0;

            for (int64_t i = 0; i < limit; ++i) {
                const int64_t r = offset + std::llround(i * stride);
                if (r >= nrows) {
                    break;
                }

                const size_t offs = ((size_t) slice * nrows + r) * row_nbytes;
                const uint8_t * src;
                if (stream_rows) {
                    std::lock_guard<std::mutex> lock(loader_mutex);
                    src = (const uint8_t *) ml.load_data_range(*tw, offs, row_nbytes, sc.data.data());
                } else {
                    src = whole + offs;
                }

                sc.sample.resize(sc.sample.size() + n_per_row);
                float * dst = sc.sample.data() + sc.sample.size() - n_per_row;
                if (src_type == GGML_TYPE_F32) {
                    std::memcpy(dst, src, n_per_row * sizeof(float));
                } else if (to_float) {
                    to_float(src, dst, n_per_row);
                } else {
                    throw std::runtime_error(format("unsupported source type %s for sampling", ggml_type_name(src_type)));
                }
                rows_sample[slice]++;
            }
        }
    }
    const float * sample = sc.sample.data();
    const int64_t n_sampled = sc.sample.size() / std::max<int64_t>(1, n_per_row);

    // ffn_down has heavy outliers: its low-bit candidates are measured on rows clipped at 4 sigma, which is what
    // a rotation that spreads the outlier energy would leave
    const bool outlier_heavy = imatrix_name.find("ffn_down") != std::string::npos;
    if (outlier_heavy) {
        sc.smoothed.resize(sc.sample.size());
        for (int64_t r = 0; r < n_sampled; ++r) {
            const float * src = sample + r * n_per_row;
            float * dst = sc.smoothed.data() + r * n_per_row;

            double mean = 0.0, m2 = 0.0;
            for (int64_t i = 0; i < n_per_row; ++i) {
                const double delta = src[i] - mean;
                mean += delta / (i + 1);
                m2   += delta * (src[i] - mean);
            }
            const float center   = mean;
            const float variance = m2 / n_per_row;
            const float clip     = 4.0f * std::sqrt(std::max(0.0f, variance));

            for (int64_t i = 0; i < n_per_row; ++i) {
                dst[i] = clip > 1e-4f ? std::clamp(src[i], center - clip, center + clip) : src[i];
            }
        }
    }

    bool mismatch = false;
    const float * vals = broadcast_side_data(values,      imatrix_name, ne2, n_per_row, sc.values,      mismatch);
    const float * acts = broadcast_side_data(activations, imatrix_name, ne2, n_per_row, sc.activations, mismatch);
    if (mismatch) {
        std::lock_guard<std::mutex> lock(log_mutex);
        LLAMA_LOG_WARN("%s: side data mismatch for %s\n", BPW_FUNC, name.c_str());
    }

    // The error is weighted by the values capped, in every slice, at exp(median + 4 * 1.4826 * MAD) of their
    // logarithms: the counterpart for the activations of the 4 sigma clip of the weights.
    const float * vals_capped = nullptr;
    if (vals) {
        sc.capped.assign(vals, vals + (size_t) ne2 * n_per_row);
        std::vector<float> logs;
        for (int64_t s = 0; s < ne2; ++s) {
            float * slice = sc.capped.data() + s * n_per_row;
            logs.clear();
            for (int64_t j = 0; j < n_per_row; ++j) {
                if (slice[j] > 0.0f) {
                    logs.push_back(std::log(slice[j]));
                }
            }
            if (logs.size() < 8 || logs.size() < (size_t) n_per_row / 2) {
                continue;
            }

            const auto mid = logs.begin() + logs.size() / 2;
            std::nth_element(logs.begin(), mid, logs.end());
            const float med = *mid;
            for (auto & d : logs) {
                d = std::fabs(d - med);
            }
            std::nth_element(logs.begin(), mid, logs.end());
            const float mad = *mid;
            if (mad <= 1e-6f * std::max(1.0f, std::fabs(med))) {
                continue;
            }

            const float cap = std::exp(med + 4.0f * 1.4826f * mad);
            for (int64_t j = 0; j < n_per_row; ++j) {
                slice[j] = std::min(slice[j], cap);
            }
        }
        vals_capped = sc.capped.data();
    }

    const bool use_wce = vals && acts && is_angle_sensitive(imatrix_name);
    sc.row_norms.clear();
    for (int64_t s = 0, row = 0; s < ne2; ++s) {
        const float * v = vals ? vals_capped + s * n_per_row : nullptr;
        const float * a = acts ? acts + s * n_per_row : nullptr;
        for (int64_t r = 0; r < rows_sample[s]; ++r, ++row) {
            const float * x = sample + row * n_per_row;
            double sum = 0.0;
            if (use_wce) {
                for (int64_t j = 0; j < n_per_row; ++j) {
                    sum += (double) x[j] * x[j] * (double) std::max(0.0f, v[j]);
                }
            } else if (v && a) {
                double bias = 0.0;
                for (int64_t j = 0; j < n_per_row; ++j) {
                    const double a_j      = a[j];
                    const double variance = std::max(0.0, (double) v[j] - a_j * a_j);
                    sum  += variance * x[j] * x[j];
                    bias += a_j * x[j];
                }
                sum += bias * bias;
            } else if (v) {
                for (int64_t j = 0; j < n_per_row; ++j) {
                    sum += std::max(0.0f, v[j]) * x[j] * x[j];
                }
            } else {
                for (int64_t j = 0; j < n_per_row; ++j) {
                    sum += x[j] * x[j];
                }
            }
            sc.row_norms.push_back(sum);
        }
    }

    // ill-conditioned weights get a larger error, squashed from [1, inf) to [1, 5]
    float kappa_factor = 1.0f;
    if (statistics && !statistics->empty()) {
        const float kappa = sample_condition_number(sc.sample, n_per_row, n_sampled);
        kappa_factor = std::isfinite(kappa) ? 1.0f + 4.0f * std::tanh(0.15f * std::log(kappa)) : 5.0f;
    }
    const auto cnif_it = cnif.find(imatrix_name);
    const float scaling_factor = (cnif_it != cnif.end() ? cnif_it->second : 1.0f) * kappa_factor;

    // the IQ types need an imatrix
    std::vector<ggml_type> types;
    for (const ggml_type type : bpw_types) {
        if ((is_iq_type(type) && !vals) || qs.ignored_types[type]) {
            continue;
        }
        const ggml_type fitting = fitting_type(tensor, type);
        if (!qs.ignored_types[fitting]) {
            types.push_back(fitting);
        }
    }
    std::sort(types.begin(), types.end());
    types.erase(std::unique(types.begin(), types.end()), types.end());

    // attention projections feed inner products, which low-bit errors distort more
    const bool ip_sensitive = has_any(imatrix_name, { "attn_q", "attn_k", "attn_o", "attn_v" });

    tn.n_elements = ggml_nelements(tensor);
    for (const ggml_type type : types) {
        if (poll_interrupt()) {
            return std::nullopt;
        }
        const float nominal_bpw = (float) ggml_type_size(type) * 8.0f / (float) ggml_blck_size(type);

        double error = quant_error(tensor, type, outlier_heavy && nominal_bpw < 3.0f ? sc.smoothed : sc.sample, rows_sample,
                vals, vals_capped, acts, use_wce, sc);
        if (ip_sensitive) {
            error *= 1.0f + 0.5f * std::pow(2.0f, 3.0f - nominal_bpw);
        }

        bpw_candidate c;
        c.type  = type;
        c.bpw   = (float) tensor_bpw_as(tensor, type);
        c.bytes = tensor_bytes_as(tensor, type);
        c.error = error * scaling_factor;
        if (c.bytes != 0) {
            tn.candidates.push_back(c);
        }
    }

    if (tn.candidates.empty()) {
        add_fallback_candidate(tn);
    }

    auto & cs = tn.candidates;
    std::sort(cs.begin(), cs.end(), [](const bpw_candidate & a, const bpw_candidate & b) {
        if (a.bytes != b.bytes) {
            return a.bytes < b.bytes;
        }
        return a.error != b.error ? a.error < b.error : a.type < b.type;
    });
    std::vector<bpw_candidate> hull;
    double min_error = BPW_INF;
    size_t last_bytes = SIZE_MAX;
    for (const auto & c : cs) {
        if (c.bytes != last_bytes && c.error < min_error) {
            min_error = c.error;
            hull.push_back(c);
        }
        last_bytes = c.bytes;
    }
    if (hull.size() >= 3) {
        const auto cross = [](const bpw_candidate & a, const bpw_candidate & b, const bpw_candidate & c) {
            return ((double) b.bytes - (double) a.bytes) * (c.error - a.error) - ((double) c.bytes - (double) a.bytes) * (b.error - a.error);
        };
        std::vector<bpw_candidate> convex;
        for (const auto & c : hull) {
            while (convex.size() >= 2 && cross(convex[convex.size() - 2], convex.back(), c) <= BPW_EPS) {
                convex.pop_back();
            }
            convex.push_back(c);
        }
        hull.swap(convex);
    }
    cs.swap(hull);

    tn.choice  = 0;
    tn.min_bpw = cs.front().bpw;
    tn.max_bpw = cs.back().bpw;
    return tn;
}

std::vector<bpw_tensor> bpw_search::measure_all() {
    std::vector<std::optional<bpw_tensor>> results(tensors.size());
    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};
    std::exception_ptr  error;
    std::mutex loader_mutex, log_mutex, error_mutex;

    const auto work = [&] {
        try {
            scratch sc;
            while (!failed.load(std::memory_order_relaxed) && !poll_interrupt()) {
                const size_t i = next.fetch_add(1);
                if (i >= tensors.size()) {
                    break;
                }
                if (!can_quantize(tensors[i]->tensor)) {
                    continue;
                }
                results[i] = measure(tensors[i], sc, loader_mutex, log_mutex);
                if (!results[i]) {
                    break;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!failed.exchange(true)) {
                error = std::current_exception();
            }
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < n_workers(); ++i) {
        threads.emplace_back(work);
    }
    for (auto & t : threads) {
        t.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }

    std::vector<bpw_tensor> all;
    for (auto & r : results) {
        if (r) {
            all.push_back(std::move(*r));
        }
    }
    return all;
}

// Chooses for every free tensor the candidate that minimizes the total error within budget bytes: a Lagrangian
// relaxation whose multiplier is found by bisection, then greedy steps for the bytes that are left.
void bpw_search::auction(size_t budget) {
    auto & ts = free_tensors;

    size_t min_bytes = 0, max_bytes = 0;
    for (const auto & tn : ts) {
        min_bytes += tn.candidates.front().bytes;
        max_bytes += tn.candidates.back().bytes;
    }
    if (budget <= min_bytes || budget >= max_bytes) {
        for (auto & tn : ts) {
            tn.choice = budget <= min_bytes ? 0 : (int) tn.candidates.size() - 1;
        }
        return;
    }

    // the choices that minimize error + mu * bits, a boosted tensor paying less for its bits; returns their bytes
    const auto relax = [&](double mu, std::vector<int> & choices) {
        size_t bytes = 0;
        choices.resize(ts.size());
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto & cs = ts[i].candidates;
            const double eff_mu = mu / ts[i].boost;
            int best = 0;
            for (int j = 1; j < (int) cs.size(); ++j) {
                const double lr = (cs[j].error - cs[best].error) + eff_mu * ((double) cs[j].bytes - (double) cs[best].bytes) * 8.0;
                if (lr < -BPW_EPS || (std::abs(lr) <= BPW_EPS && cs[j].bytes < cs[best].bytes)) {
                    best = j;
                }
            }
            choices[i] = best;
            bytes += cs[best].bytes;
        }
        return bytes;
    };
    const auto set_choices = [&](const std::vector<int> & choices) {
        for (size_t i = 0; i < ts.size(); ++i) {
            ts[i].choice = choices[i];
        }
    };
    const auto bytes_now = [&] {
        size_t bytes = 0;
        for (const auto & tn : ts) {
            bytes += tn.chosen().bytes;
        }
        return bytes;
    };
    const auto cost_now = [&] {
        double cost = 0.0;
        for (const auto & tn : ts) {
            cost += tn.boost * tn.chosen().error;
        }
        return cost;
    };

    std::vector<int> ch_lo, ch_mid, ch_under, ch_over; // at mu 0, and the closest to the budget from below and above
    relax(0.0, ch_lo);

    double mu_lo = 0.0;
    double mu_hi = 1.0;
    for (int i = 0; i < 60 && relax(mu_hi, ch_mid) > budget; ++i) {
        mu_hi *= 2.0;
    }

    double gap_under = BPW_INF;
    double gap_over  = BPW_INF;
    for (int i = 0; i < 40; ++i) {
        const double mu    = 0.5 * (mu_lo + mu_hi);
        const size_t bytes = relax(mu, ch_mid);
        const double gap   = std::abs((double) bytes - (double) budget);
        const bool   over  = bytes > budget;

        (over ? mu_lo : mu_hi) = mu;
        if (gap < (over ? gap_over : gap_under)) {
            (over ? gap_over : gap_under) = gap;
            (over ? ch_over : ch_under)   = ch_mid;
        }
    }
    set_choices(ch_under.empty() ? ch_over : ch_under);

    struct upgrade {
        int    index;
        int    next_choice;
        double score;

        bool operator<(const upgrade & other) const { return score < other.score; }
    };

    const auto spend_rest = [&] {
        size_t used = bytes_now();
        std::priority_queue<upgrade> queue;

        const auto offer = [&](int i) {
            const auto & tn = ts[i];
            const int next = tn.choice + 1;
            if (next >= (int) tn.candidates.size()) {
                return;
            }
            const double gain  = std::max(0.0, tn.chosen().error - tn.candidates[next].error);
            const double bytes = (double) (tn.candidates[next].bytes - tn.chosen().bytes);
            if (bytes > BPW_EPS) {
                queue.push({ i, next, gain / bytes * tn.boost });
            }
        };
        for (size_t i = 0; i < ts.size(); ++i) {
            offer((int) i);
        }

        while (!queue.empty()) {
            const upgrade top = queue.top();
            queue.pop();

            auto & tn = ts[top.index];
            if (tn.choice >= top.next_choice) {
                continue;
            }
            const size_t delta = tn.candidates[top.next_choice].bytes - tn.chosen().bytes;
            if (used + delta <= budget) {
                used += delta;
                tn.choice = top.next_choice;
                offer(top.index);
            }
        }
    };

    spend_rest();

    std::vector<int> under(ts.size());
    for (size_t i = 0; i < ts.size(); ++i) {
        under[i] = ts[i].choice;
    }
    const double under_cost = cost_now();

    // Steps up cannot trade one large tensor for several small ones, so the budget is also approached from above:
    // drop the steps that cost the least error per byte, counting no more bytes than are still over the budget.
    set_choices(ch_over.empty() ? ch_lo : ch_over);
    for (size_t used = bytes_now(); used > budget; ) {
        bpw_tensor * best = nullptr;
        double best_score = BPW_INF;
        for (auto & tn : ts) {
            if (tn.choice == 0) {
                continue;
            }
            const auto & smaller = tn.candidates[tn.choice - 1];
            const double err   = tn.boost * std::max(0.0, smaller.error - tn.chosen().error);
            const size_t freed = tn.chosen().bytes - smaller.bytes;
            const double score = err / (double) std::min(freed, used - budget);
            if (score < best_score) {
                best_score = score;
                best = &tn;
            }
        }
        if (!best) {
            break;
        }
        used -= best->chosen().bytes - best->candidates[best->choice - 1].bytes;
        best->choice--;
    }
    spend_rest();

    // a gain of less than 8% is not trusted
    if (bytes_now() > budget || cost_now() >= under_cost * (1.0 - 0.08)) {
        set_choices(under);
    }
}

static std::vector<size_t> matching_tensors(const std::vector<bpw_tensor> & ts, const char * pattern) {
    const std::regex regex(pattern);
    std::vector<size_t> res;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (std::regex_match(ts[i].name(), regex)) {
            res.push_back(i);
        }
    }
    return res;
}

// moves the free tensors for which pin(index, tensor) is true to the pinned ones, as it left them, and spends the
// rest of the budget on the others again
template <typename F>
static void pin_and_reallocate(bpw_search & search, size_t budget, F && pin) {
    size_t pinned_bytes = 0;
    std::vector<bpw_tensor> rest;
    for (size_t i = 0; i < search.free_tensors.size(); ++i) {
        auto & tn = search.free_tensors[i];
        if (pin(i, tn)) {
            pinned_bytes += tn.chosen().bytes;
            search.pinned.push_back(std::move(tn));
        } else {
            rest.push_back(std::move(tn));
        }
    }
    search.free_tensors = std::move(rest);
    search.auction(budget > pinned_bytes ? budget - pinned_bytes : 0);
}

// A dense ffn_down that ended more than 2 bpw below the median of its role gets the smallest quantized type at or
// above that median instead.
void bpw_search::cap_dense_ffn_down(size_t budget) {
    const std::vector<size_t> role = matching_tensors(free_tensors, "blk\\.[0-9]+\\.ffn_down\\.weight");
    if (role.size() < 8) {
        return;
    }

    std::vector<double> role_bpw;
    for (const size_t i : role) {
        role_bpw.push_back(free_tensors[i].chosen().bpw);
    }
    std::sort(role_bpw.begin(), role_bpw.end());
    const size_t mid = role_bpw.size() / 2;
    const double median_bpw = role_bpw.size() % 2 ? role_bpw[mid] : 0.5 * (role_bpw[mid - 1] + role_bpw[mid]);

    std::vector<size_t> outliers;
    for (const size_t i : role) {
        if (median_bpw - (double) free_tensors[i].chosen().bpw > 2.0) {
            outliers.push_back(i);
        }
    }
    if (outliers.empty()) {
        return;
    }

    // between types of the same nominal bpw: K-quants first, then IQ, then the legacy types
    const auto family_rank = [](ggml_type type) {
        return is_in(type, { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) ? 0 : is_iq_type(type) ? 1 : 2;
    };

    ggml_type fill      = GGML_TYPE_Q8_0;
    double    fill_bpw  = BPW_INF;
    int       fill_rank = 3;
    for (const ggml_type type : bpw_types) {
        const double nominal = bits_per_weight(type);
        if (!ggml_is_quantized(type) || qs.ignored_types[type] || nominal < median_bpw) {
            continue;
        }
        const int rank = family_rank(type);
        if (nominal < fill_bpw || (nominal == fill_bpw && rank < fill_rank)) {
            fill      = type;
            fill_bpw  = nominal;
            fill_rank = rank;
        }
    }
    if (fill_bpw == BPW_INF && qs.ignored_types[fill]) {
        LLAMA_LOG_WARN("\t%s: ffn_down type %s is ignored by --target-exclude, keeping the auto-selected type\n", BPW_FUNC, ggml_type_name(fill));
        return;
    }

    pin_and_reallocate(*this, budget, [&](size_t i, bpw_tensor & tn) {
        if (!std::binary_search(outliers.begin(), outliers.end(), i)) {
            return false;
        }
        const ggml_type type = fitting_type(tn.w->tensor, fill);
        if (qs.ignored_types[type]) {
            return false;
        }
        tn.choice = tn.candidate_of(type);
        return true;
    });
}

// Expert down-projections that ended above their gate and up siblings (by the element-weighted mean bpw) are
// limited to the bpw of the siblings, which keep their types.
void bpw_search::cap_expert_ffn_down(size_t budget) {
    const auto mean_bpw = [&](const std::vector<size_t> & members) {
        double num = 0.0;
        double den = 0.0;
        for (const size_t i : members) {
            const auto & tn = free_tensors[i];
            num += (double) tn.n_elements * (double) tn.chosen().bpw;
            den += (double) tn.n_elements;
        }
        return den > 0.0 ? num / den : -1.0;
    };

    const std::vector<size_t> role = matching_tensors(free_tensors, "blk\\.[0-9]+\\.ffn_down_exps\\.weight");
    const std::vector<size_t> gate = matching_tensors(free_tensors, "blk\\.[0-9]+\\.ffn_gate_exps\\.weight");
    const std::vector<size_t> up   = matching_tensors(free_tensors, "blk\\.[0-9]+\\.ffn_up_exps\\.weight");

    const double sibling_bpw = std::max(mean_bpw(gate), mean_bpw(up));
    if (role.empty() || sibling_bpw <= 0.0 || mean_bpw(role) <= sibling_bpw) {
        return;
    }

    const auto above = [&](const bpw_candidate & c) {
        return (double) c.bpw > sibling_bpw;
    };
    const auto is_role = [&](size_t i) {
        return std::binary_search(role.begin(), role.end(), i);
    };
    if (std::none_of(role.begin(), role.end(), [&](size_t i) { return above(free_tensors[i].chosen()); })) {
        return;
    }

    pin_and_reallocate(*this, budget, [&](size_t i, bpw_tensor & tn) {
        if (std::binary_search(gate.begin(), gate.end(), i) || std::binary_search(up.begin(), up.end(), i)) {
            return true;
        }
        if (!is_role(i)) {
            return false;
        }
        auto & cs = tn.candidates;

        if (!above(tn.chosen())) {
            const ggml_type chosen = tn.chosen().type;
            std::vector<bpw_candidate> kept;
            std::copy_if(cs.begin(), cs.end(), std::back_inserter(kept), [&](const bpw_candidate & c) { return !above(c); });
            for (size_t j = 0; j < kept.size(); ++j) {
                if (kept[j].type == chosen) {
                    tn.choice = (int) j;
                    cs.swap(kept);
                    break;
                }
            }
            return false;
        }

        int best = -1;
        for (int j = 0; j < (int) cs.size(); ++j) {
            if (!above(cs[j]) && (best == -1 || cs[j].bpw > cs[best].bpw)) {
                best = j;
            }
        }
        if (best == -1) {
            return false;
        }
        tn.choice = best;
        return true;
    });
}

std::unordered_map<std::string, ggml_type> bpw_search::mix() const {
    std::unordered_map<std::string, std::pair<const bpw_tensor *, bool>> chosen;
    for (const auto & tn : free_tensors) {
        chosen[tn.name()] = { &tn, false };
    }
    for (const auto & tn : pinned) {
        chosen[tn.name()] = { &tn, true };
    }

    std::unordered_map<std::string, ggml_type> res;
    LLAMA_LOG_INFO("\t%s: tensor quantization mix:\n", BPW_FUNC);
    for (const auto * tw : tensors) {
        const std::string name = ggml_get_name(tw->tensor);
        const auto it = chosen.find(name);
        if (it == chosen.end()) {
            continue;
        }
        const auto & [tn, is_pinned] = it->second;
        const auto & c = tn->chosen();

        LLAMA_LOG_INFO("\t%s: %45s %s\t%8s, \t%1.4f bpw,\terror: %.4f%s\n",
            BPW_FUNC, name.c_str(), tn->boost > 1.0f ? "\xe2\xac\x86\xef\xb8\x8e" : "-",
            ggml_type_name(c.type), c.bpw, c.error, is_pinned ? " (pinned)" : "");

        res[name] = c.type;
    }
    return res;
}

std::unordered_map<std::string, ggml_type> bpw_search::run() {
    if (qs.has_ignored_types && std::all_of(std::begin(bpw_types), std::end(bpw_types), [&](ggml_type t) { return qs.ignored_types[t]; })) {
        throw std::runtime_error(format("%s: --target-exclude bars every quant type in the selection pool\n", BPW_FUNC));
    }

    init_model_id();
    init_checkpoint_file();
    if (params->state_file && !checkpoint_file.empty()) {
        load_checkpoint();
    }
    init_cnif();

    std::vector<bpw_tensor> all = measure_all();

    if (interrupted) {
        // what a checkpoint knew of the tensors that were not reached is kept
        std::unordered_set<std::string> reached;
        for (const auto & tn : all) {
            reached.insert(tn.name());
        }
        for (const auto * tw : tensors) {
            const auto it = checkpoint.find(ggml_get_name(tw->tensor));
            if (it != checkpoint.end() && !reached.count(it->first)) {
                all.push_back(it->second);
                all.back().w = tw;
            }
        }

        if (!params->state_file) {
            LLAMA_LOG_INFO("\n\t%s: interrupted\n", BPW_FUNC);
        } else if (qs.has_ignored_types) {
            LLAMA_LOG_WARN("\n\t%s: interrupted; state checkpoint is not written while --target-exclude is active\n", BPW_FUNC);
        } else {
            LLAMA_LOG_INFO("\n\t%s: interrupted, saving progress for %zu tensors to %s\n", BPW_FUNC, all.size(), checkpoint_file.c_str());
            save_checkpoint(all);
        }
        throw std::runtime_error("interrupted");
    }

    if (params->state_file) {
        if (qs.has_ignored_types) {
            LLAMA_LOG_WARN("\t%s: state checkpoint cannot be saved while --target-exclude is active\n", BPW_FUNC);
        } else {
            save_checkpoint(all);
        }
    }

    if (all.empty()) {
        return {};
    }

    size_t n_elements = 0;
    size_t fixed_bytes = 0; // of everything the search does not size: tensors that are not quantized, pinned ones, metadata
    for (const auto * tw : tensors) {
        n_elements += (size_t) ggml_nelements(tw->tensor);
        if (!can_quantize(tw->tensor)) {
            fixed_bytes += ggml_nbytes(tw->tensor);
        }
    }

    size_t pinned_bytes = 0, pinned_min_bytes = 0, pinned_elements = 0;
    size_t min_total = 0, max_total = 0, free_elements = 0;
    for (auto & tn : all) {
        if (is_locked(tn.name())) {
            tn.choice = tn.candidate_of(tensor_type_fallback(qs, tn.w->tensor, locked->at(tn.name())));
            pinned_bytes     += tn.chosen().bytes;
            pinned_min_bytes += tn.candidates.front().bytes;
            pinned_elements  += tn.n_elements;
            pinned.push_back(std::move(tn));
        } else {
            min_total     += tn.candidates.front().bytes;
            max_total     += tn.candidates.back().bytes;
            free_elements += tn.n_elements;
            free_tensors.push_back(std::move(tn));
        }
    }
    fixed_bytes += pinned_bytes;

    const bool by_size = params->target_size != -1;
    size_t total_budget;
    if (by_size) {
        fixed_bytes += gguf_get_meta_size(ml.metadata);
        total_budget = (size_t) params->target_size;
    } else {
        total_budget = std::llround(params->target_bpw * (double) n_elements / 8.0);
    }

    const size_t min_bytes          = fixed_bytes + min_total;
    const size_t unpinned_min_bytes = min_bytes - pinned_bytes + pinned_min_bytes;
    const bool   clamped            = total_budget < min_bytes;

    const auto size_str = [&](size_t bytes) {
        return by_size ? format("%zu bytes", bytes) : format("%.4f bpw", (double) bytes * 8.0 / n_elements);
    };
    const std::string requested = by_size ? format("file size %zu", total_budget) : format("bpw %.4f", params->target_bpw);

    size_t budget = min_total; // for the free tensors
    if (!clamped) {
        budget = total_budget - fixed_bytes;
        if (!pinned.empty() && budget > max_total) {
            LLAMA_LOG_WARN("\t%s: target %s is not reachable with the pinned tensors (maximum ~%s); clamping to maximum\n",
                BPW_FUNC, requested.c_str(), size_str(fixed_bytes + max_total).c_str());
        }
    } else if (total_budget >= unpinned_min_bytes) {
        throw std::runtime_error(format("%s: target %s is not reachable with the pinned tensors (minimum ~%s)",
            BPW_FUNC, requested.c_str(), size_str(min_bytes).c_str()));
    } else {
        const std::string with_pins = pinned.empty() ? "" : format(" (~%s with the pinned tensors)", size_str(min_bytes).c_str());
        LLAMA_LOG_WARN("\t%s: requested %s is smaller than minimum possible model size (~%s); clamping to minimum%s\n",
            BPW_FUNC, requested.c_str(), size_str(unpinned_min_bytes).c_str(), with_pins.c_str());
    }

    if (!pinned.empty() && !free_tensors.empty()) {
        const size_t all_elements = pinned_elements + free_elements;
        const double shared_bpw   = std::max(0.0, 8.0 * ((double) total_budget - (double) (fixed_bytes - pinned_bytes)) / (double) all_elements);
        const double rest_bpw     = 8.0 * (double) std::min(budget, max_total) / (double) free_elements;
        LLAMA_LOG_INFO("\t%s: pinning %zu tensors (%.2f%% of weights) leaves %.4f bpw available for the rest\n",
            BPW_FUNC, pinned.size(), 100.0 * pinned_elements / all_elements, rest_bpw);

        if (!clamped && rest_bpw < BPW_BOOST_TAPER && shared_bpw >= BPW_BOOST_TAPER) {
            LLAMA_LOG_WARN("\t%s: remaining bpw is below the %.1f safety limit; model's quality may be severely compromised\n", BPW_FUNC, BPW_BOOST_TAPER);
        }
    }

    if (budget <= min_total || budget >= max_total) {
        for (auto & tn : free_tensors) {
            tn.choice = budget <= min_total ? 0 : (int) tn.candidates.size() - 1;
        }
        return mix();
    }

    const double global_bpw = 8.0 * (double) budget / (double) free_elements;
    const bool   tapered    = global_bpw < BPW_BOOST_TAPER;
    for (auto & tn : free_tensors) {
        const std::string name = tn.name();
        if (name.find("ffn_down.weight") != std::string::npos) {
            if (!tapered) {
                tn.boost = 6.0f;
            } else {
                for (auto & c : tn.candidates) {
                    c.error *= 1.0 + std::pow(2.0, 3.0 - c.bpw);
                }
            }
        } else if (name == "output.weight") {
            tn.boost = 3.0f;
        } else if (name.find("attn_v") != std::string::npos) {
            tn.boost = 1.25f;
        } else if (qs.has_tied_embeddings && name == "token_embd.weight" && !tapered) {
            // less for an embedding matrix that holds more than a tenth of the weights
            const double share = (double) tn.n_elements / (double) free_elements;
            tn.boost = share <= 0.10 ? 2.5f : (float) std::max(1.25, 2.5 * (1.0 - 3.0 * (share - 0.10)));
        }
    }

    auction(budget);

    if (tapered) {
        cap_expert_ffn_down(budget);
    } else {
        cap_dense_ffn_down(budget);
    }

    return mix();
}

static std::unordered_map<std::string, ggml_type> target_bpw_type(
        llama_model_loader & ml,
        quantize_state_impl & qs,
        const std::vector<weight_ptr> & tensors,
        const std::map<int, std::string> & mapped,
        const side_data * values_data,
        const side_data * activations_data,
        const side_data * statistics_data,
        const std::vector<std::string> * stats_schema,
        const std::unordered_map<std::string, ggml_type> * locked_tensors,
        int nthread) {
    bpw_search search{ ml, qs, tensors, mapped, values_data, activations_data, statistics_data, stats_schema, locked_tensors, nthread };
    return search.run();
}

static bool tensor_requires_imatrix(const char * tensor_name, ggml_type dst_type, llama_ftype ftype) {
    if (tensor_name_match_token_embd(tensor_name) || tensor_name_match_output_weight(tensor_name)) {
        return false;
    }
    // of the K-quants only the Q2_K tensors of a Q2_K_S file need one
    return is_in(dst_type, { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S })
        || (dst_type == GGML_TYPE_Q2_K && ftype == FT(Q2_K_S));
}

ggml_type llama_ftype_get_default_type(llama_ftype ftype) {
    static const std::pair<llama_ftype, ggml_type> defaults[] = {
        { LLAMA_FTYPE_ALL_F32, GGML_TYPE_F32   },
        { FT(F16),       GGML_TYPE_F16     },
        { FT(BF16),      GGML_TYPE_BF16    },
        { FT(Q1_0),      GGML_TYPE_Q1_0    },
        { FT(Q2_0),      GGML_TYPE_Q2_0    },
        { FT(Q4_0),      GGML_TYPE_Q4_0    },
        { FT(Q4_1),      GGML_TYPE_Q4_1    },
        { FT(Q5_0),      GGML_TYPE_Q5_0    },
        { FT(Q5_1),      GGML_TYPE_Q5_1    },
        { FT(Q8_0),      GGML_TYPE_Q8_0    },
        { FT(MXFP4_MOE), GGML_TYPE_MXFP4   },
        { FT(Q2_K_S),    GGML_TYPE_Q2_K    },
        { FT(Q2_K),      GGML_TYPE_Q2_K    },
        { FT(Q3_K_S),    GGML_TYPE_Q3_K    },
        { FT(Q3_K_M),    GGML_TYPE_Q3_K    },
        { FT(Q3_K_L),    GGML_TYPE_Q3_K    },
        { FT(Q4_K_S),    GGML_TYPE_Q4_K    },
        { FT(Q4_K_M),    GGML_TYPE_Q4_K    },
        { FT(Q5_K_S),    GGML_TYPE_Q5_K    },
        { FT(Q5_K_M),    GGML_TYPE_Q5_K    },
        { FT(Q6_K),      GGML_TYPE_Q6_K    },
        { FT(TQ1_0),     GGML_TYPE_TQ1_0   },
        { FT(TQ2_0),     GGML_TYPE_TQ2_0   },
        { FT(IQ1_S),     GGML_TYPE_IQ1_S   },
        { FT(IQ1_M),     GGML_TYPE_IQ1_M   },
        { FT(IQ2_XXS),   GGML_TYPE_IQ2_XXS },
        { FT(IQ2_XS),    GGML_TYPE_IQ2_XS  },
        { FT(IQ2_S),     GGML_TYPE_IQ2_XS  },
        { FT(IQ2_M),     GGML_TYPE_IQ2_S   },
        { FT(IQ3_XXS),   GGML_TYPE_IQ3_XXS },
        { FT(IQ3_XS),    GGML_TYPE_IQ3_S   },
        { FT(IQ3_S),     GGML_TYPE_IQ3_S   },
        { FT(IQ3_M),     GGML_TYPE_IQ3_S   },
        { FT(IQ4_NL),    GGML_TYPE_IQ4_NL  },
        { FT(IQ4_XS),    GGML_TYPE_IQ4_XS  },
    };
    for (const auto & [file_type, tensor_type] : defaults) {
        if (file_type == ftype) {
            return tensor_type;
        }
    }
    return GGML_TYPE_COUNT;
}

static void llama_model_quantize_impl(const std::string & fname_inp, const std::string & fname_out, const llama_model_quantize_params * params) {
    llama_ftype ftype = params->ftype;
    const int nthread = params->nthread > 0 ? params->nthread : (int) std::thread::hardware_concurrency();

    const ggml_type default_type = llama_ftype_get_default_type(ftype);
    if (default_type == GGML_TYPE_COUNT) {
        throw std::runtime_error(format("invalid output file type %d\n", ftype));
    }

    // mmap is faster on Linux and, with a hot cache, on Windows; on macOS it may be slower
#if defined(__linux__) || defined(_WIN32)
    constexpr llama_load_mode load_mode = LLAMA_LOAD_MODE_MMAP;
#else
    constexpr llama_load_mode load_mode = LLAMA_LOAD_MODE_NONE;
#endif

    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, fname_inp, splits, nullptr, load_mode,
        /*check_tensors*/ true, /*no_alloc*/ false, /*load_mtp*/ true, params->kv_overrides, nullptr);
    ml.init_mappings(false);

    std::unique_ptr<llama_model> model(llama_model_create(ml, llama_model_default_params()));
    model->load_hparams(ml);
    model->load_stats(ml);

    quantize_state_impl qs(*model, params);

    if (params->only_copy) {
        ftype = ml.ftype;
    }

    side_data vdata, adata, sdata;
    std::vector<std::string> schema;
    const side_data * values_data      = nullptr;
    const side_data * activations_data = nullptr;
    const side_data * statistics_data  = nullptr;
    const std::vector<std::string> * stats_schema = nullptr;

    const auto copy_side_data = [](const llama_model_imatrix_data * src, side_data & dst) {
        for (; src->name != nullptr; src++) {
            dst.emplace(src->name, std::vector<float>(src->data, src->data + src->size));
        }
        return &dst;
    };
    const auto find_non_finite = [](const side_data & data) -> const float * {
        for (const auto & kv : data) {
            for (const float & f : kv.second) {
                if (!std::isfinite(f)) {
                    return &f;
                }
            }
        }
        return nullptr;
    };

    if (params->imatrix) {
        values_data = copy_side_data(params->imatrix, vdata);
        LLAMA_LOG_INFO("%s: have importance matrix data with %d entries", __func__, (int) vdata.size());
        qs.has_imatrix = true;
        if (const float * f = find_non_finite(vdata)) {
            throw std::runtime_error(format("imatrix contains non-finite value %f\n", *f));
        }
    }
    if (params->activations) {
        activations_data = copy_side_data(params->activations, adata);
        LLAMA_LOG_INFO(" - %d activations", (int) adata.size());
        if (const float * f = find_non_finite(adata)) {
            throw std::runtime_error(format("activations contain non-finite value %f\n", *f));
        }
    }
    if (params->statistics) {
        statistics_data = copy_side_data(params->statistics, sdata);
        if (params->stats_schema) {
            for (const char * const * s = params->stats_schema; *s != nullptr; s++) {
                schema.emplace_back(*s);
            }
            stats_schema = &schema;
        }
        LLAMA_LOG_INFO(" and %d statistics", (int) sdata.size());
    }
    LLAMA_LOG_INFO("\n");

    const auto kv = [&ml](llm_kv key) {
        return ml.llm_kv(key);
    };

    gguf_context_ptr ctx_out { gguf_init_empty() };
    gguf_set_kv     (ctx_out.get(), ml.metadata);
    gguf_set_val_u32(ctx_out.get(), kv(LLM_KV_GENERAL_QUANTIZATION_VERSION).c_str(), GGML_QNT_VERSION);
    gguf_set_val_u32(ctx_out.get(), kv(LLM_KV_GENERAL_FILE_TYPE).c_str(), ftype);
    for (const llm_kv key : { LLM_KV_SPLIT_NO, LLM_KV_SPLIT_COUNT, LLM_KV_SPLIT_TENSORS_COUNT }) {
        gguf_remove_key(ctx_out.get(), kv(key).c_str());
    }

    for (const llama_model_kv_override * o = params->kv_overrides; o && o->key[0] != 0; ++o) {
        switch (o->tag) {
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT:
                gguf_set_val_f32(ctx_out.get(), o->key, o->val_f64);
                break;
            case LLAMA_KV_OVERRIDE_TYPE_INT:
                // written as UINT32, see https://github.com/ggml-org/llama.cpp/pull/14182
                gguf_set_val_u32(ctx_out.get(), o->key, (uint32_t) std::abs(o->val_i64));
                break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL:
                gguf_set_val_bool(ctx_out.get(), o->key, o->val_bool);
                break;
            case LLAMA_KV_OVERRIDE_TYPE_STR:
                gguf_set_val_str(ctx_out.get(), o->key, o->val_str);
                break;
            default:
                LLAMA_LOG_WARN("%s: unknown KV override type for key %s\n", __func__, o->key);
        }
    }

    // the first layer that has no kv cache of its own, or -1
    int n_unused_kv_from = -1;
    {
        uint32_t n_block  = 0;
        uint32_t n_shared = 0;
        ml.get_key(LLM_KV_BLOCK_COUNT, n_block, false);
        ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_shared, false);
        if (n_shared > 0 && n_shared <= n_block) {
            n_unused_kv_from = (int) (n_block - n_shared);
        }
    }

    std::vector<int> prune_list;
    for (const int32_t * p = params->prune_layers; p && *p != -1; p++) {
        prune_list.push_back(*p);
    }

    std::map<int, std::string> mapped;
    int blk_id = 0;
    std::vector<weight_ptr> tensors;
    std::unordered_set<std::string> unused_kv_tensors;
    for (const auto & [name, weight] : ml.weights_map) {
        const std::string remapped_name = remap_layer(name, prune_list, mapped, blk_id);
        if (remapped_name.empty()) {
            LLAMA_LOG_DEBUG("%s: pruning tensor %s\n", __func__, name.c_str());
            continue;
        }
        if (remapped_name != name) {
            ggml_set_name(weight.tensor, remapped_name.c_str());
            LLAMA_LOG_DEBUG("%s: tensor %s remapped to %s\n", __func__, name.c_str(), ggml_get_name(weight.tensor));
        }
        if (tensor_name_match_unused_kv(name, n_unused_kv_from)) {
            unused_kv_tensors.insert(remapped_name);
        }
        tensors.push_back(&weight);
    }

    if (!prune_list.empty()) {
        gguf_set_val_u32(ctx_out.get(), kv(LLM_KV_BLOCK_COUNT).c_str(), blk_id);
    }

    // one output file for each split of the input, whose indices are taken to be continuous
    uint16_t n_split = 1;
    if (params->keep_split) {
        std::sort(tensors.begin(), tensors.end(), [](weight_ptr a, weight_ptr b) {
            return a->idx != b->idx ? a->idx < b->idx : a->offs < b->offs;
        });
        for (const auto * w : tensors) {
            n_split = std::max<uint16_t>(w->idx + 1, n_split);
        }
    }

    std::vector<tensor_metadata> metadata(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        metadata[i].name = ggml_get_name(tensors[i]->tensor);
    }
    qs.count_roles(metadata);

    std::vector<gguf_context_ptr> ctx_outs(n_split);
    ctx_outs[0] = std::move(ctx_out);

    bool will_require_imatrix = false; // only told at the end of a dry run

    for (size_t i = 0; i < tensors.size(); ++i) {
        const ggml_tensor * tensor = tensors[i]->tensor;
        tensor_metadata & tm = metadata[i];

        auto & ctx = ctx_outs[params->keep_split ? tensors[i]->idx : 0];
        if (!ctx) {
            ctx.reset(gguf_init_empty());
        }
        gguf_add_tensor(ctx.get(), tensor);

        tm.allows_quantization = tensor_allows_quantization(params, model->arch, tensor);
        tm.target_type         = llama_tensor_get_type(qs, params->ftype, tensor, default_type, tm);

        if (tm.allows_quantization && unused_kv_tensors.count(tm.name)) {
            tm.target_type = tensor_type_fallback(qs, tensor, GGML_TYPE_Q4_0);
            LLAMA_LOG_INFO("%s: unused tensor (%s shares an earlier layer's kv cache) - converting to %s\n",
                __func__, tm.name.c_str(), ggml_type_name(tm.target_type));
        }

        if (tm.target_type != tensor->type && ggml_needs_scale(tm.target_type)) {
            throw std::runtime_error(format("cannot quantize %s to %s: this type needs a weight scale that llama-quantize does not compute",
                tm.name.c_str(), ggml_type_name(tm.target_type)));
        }

        tm.requires_imatrix = tensor_requires_imatrix(tensor->name, tm.target_type, ftype);

        if (params->imatrix) {
            tm.remapped_imatrix_name = remap_imatrix(tensor->name, mapped);
        } else if (tm.allows_quantization && tm.requires_imatrix) {
            if (!params->dry_run) {
                LLAMA_LOG_ERROR("\n============================================================================\n"
                                " ERROR: this quantization requires an importance matrix!\n"
                                "        - offending tensor: %s\n"
                                "        - target type: %s\n"
                                "============================================================================\n\n",
                                tm.name.c_str(), ggml_type_name(tm.target_type));
                throw std::runtime_error("this quantization requires an imatrix!");
            }
            will_require_imatrix = true;
        }
    }

    if (values_data) {
        std::vector<std::string> no_imatrix;
        for (const auto & tm : metadata) {
            const char * name = tm.name.c_str();
            if (tm.allows_quantization && !unused_kv_tensors.count(tm.name)
                    && !tensor_name_match_token_embd(name) && !tensor_name_match_output_weight(name)
                    && !values_data->count(tm.remapped_imatrix_name)) {
                no_imatrix.push_back(tm.name);
            }
        }
        if (!no_imatrix.empty()) {
            LLAMA_LOG_WARN("%s: %zu quantizable tensors have no imatrix data:\n", __func__, no_imatrix.size());
            for (const auto & name : no_imatrix) {
                LLAMA_LOG_WARN("%s:     %s\n", __func__, name.c_str());
            }
        }
    }

    if (n_split > 1) {
        for (size_t i = 0; i < ctx_outs.size(); ++i) {
            gguf_set_val_u16(ctx_outs[i].get(), kv(LLM_KV_SPLIT_NO).c_str(), i);
            gguf_set_val_u16(ctx_outs[i].get(), kv(LLM_KV_SPLIT_COUNT).c_str(), n_split);
            gguf_set_val_i32(ctx_outs[i].get(), kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str(), (int32_t) tensors.size());
        }
    }

    if ((params->target_bpw != -1.0f || params->target_size != -1) && !params->only_copy) {
        if (!params->imatrix) {
            throw std::runtime_error(format("--target-bpw/--target-size require an imatrix but none was provided\n"));
        }
        if (params->pure) {
            LLAMA_LOG_WARN("%s: --target-bpw/--target-size specified with --pure, ignoring --pure\n", __func__);
        }
        if (params->target_size >= 0) {
            LLAMA_LOG_INFO("%s: computing tensor quantization mix to achieve file size %.2f MiB\n", __func__, (double) params->target_size / 1024.0 / 1024.0);
        } else {
            LLAMA_LOG_INFO("%s: computing tensor quantization mix to achieve %.4f bpw\n", __func__, params->target_bpw);
        }

        const auto ignored = [&](ggml_type type) {
            return type < GGML_TYPE_COUNT && qs.ignored_types[type];
        };
        if (qs.has_ignored_types) {
            std::string barred;
            for (size_t i = 0; i < qs.ignored_types.size(); ++i) {
                if (qs.ignored_types[i]) {
                    barred += barred.empty() ? "" : ", ";
                    barred += ggml_type_name((ggml_type) i);
                }
            }
            LLAMA_LOG_INFO("%s: --target-exclude ignores quant types: %s\n", __func__, barred.c_str());

            for (const auto & p : qs.tensor_type_patterns) {
                if (ignored(p.type)) {
                    LLAMA_LOG_WARN("%s: --tensor-type pattern '%s' pins type %s which is ignored by --target-exclude, keeping the pinned type\n",
                        __func__, p.pattern.c_str(), ggml_type_name(p.type));
                }
            }
            const std::pair<const char *, ggml_type> type_flags[] = {
                { "--token-embedding-type", params->token_embedding_type },
                { "--output-tensor-type",   params->output_tensor_type   },
            };
            for (const auto & [flag, type] : type_flags) {
                if (ignored(type)) {
                    LLAMA_LOG_WARN("%s: %s pins type %s which is ignored by --target-exclude, keeping the pinned type\n", __func__, flag, ggml_type_name(type));
                }
            }
        }

        const bool embd_type_given   = params->token_embedding_type < GGML_TYPE_COUNT;
        const bool output_type_given = params->output_tensor_type < GGML_TYPE_COUNT;
        std::unordered_map<std::string, ggml_type> locked_tensors;
        for (const auto & tm : metadata) {
            if (!tm.allows_quantization) {
                continue;
            }
            ggml_type locked = qs.type_override(tm.name.c_str());
            if (tm.role == ROLE_TOKEN_EMBD) {
                if (embd_type_given && (locked == GGML_TYPE_COUNT || tm.name != "per_layer_token_embd.weight")) {
                    locked = params->token_embedding_type;
                } else if (locked == GGML_TYPE_COUNT && qs.has_tied_embeddings && output_type_given) {
                    locked = params->output_tensor_type; // as in llama_tensor_get_type_impl()
                }
            } else if (tm.role == ROLE_OUTPUT && output_type_given) {
                locked = params->output_tensor_type;
            }
            if (locked != GGML_TYPE_COUNT) {
                locked_tensors[tm.name] = locked;
            }
        }
        // no budget for the unused kv tensors
        for (const auto & tm : metadata) {
            if (tm.allows_quantization && unused_kv_tensors.count(tm.name)) {
                locked_tensors[tm.name] = tm.target_type;
            }
        }

        const auto bpw_overrides = target_bpw_type(ml, qs, tensors, mapped, values_data, activations_data, statistics_data, stats_schema,
            locked_tensors.empty() ? nullptr : &locked_tensors, nthread);
        for (auto & tm : metadata) {
            if (const auto it = bpw_overrides.find(tm.name); it != bpw_overrides.end()) {
                tm.target_type      = it->second;
                tm.requires_imatrix = tensor_requires_imatrix(tm.name.c_str(), tm.target_type, ftype);
            }
        }
    }

    const size_t max_buf_size = params->max_buf_size ? params->max_buf_size : LLAMA_QUANT_MAX_BUF_SIZE;

    std::vector<no_init<uint8_t>> read_data;
    std::vector<no_init<uint8_t>> work;
    std::vector<no_init<float>>   f32_conv_buf;

    // an output file starts with room for its metadata, which is written when the file is closed
    int cur_split = -1;
    std::ofstream fout;
    const auto close_ofstream = [&] {
        if (!fout.is_open()) {
            return;
        }
        std::vector<uint8_t> meta(gguf_get_meta_size(ctx_outs[cur_split].get()));
        gguf_get_meta_data(ctx_outs[cur_split].get(), meta.data());
        fout.seekp(0);
        fout.write((const char *) meta.data(), meta.size());
        fout.close();
    };
    const auto new_ofstream = [&](int index) {
        cur_split = index;
        GGML_ASSERT(ctx_outs[cur_split] && "Find uninitialized gguf_context");
        std::string fname = fname_out;
        if (params->keep_split) {
            std::vector<char> split_path(fname_out.size() + sizeof("-00000-of-00000.gguf"), 0);
            llama_split_path(split_path.data(), split_path.size(), fname_out.c_str(), cur_split, n_split);
            fname = split_path.data();
        }

        fout = std::ofstream(fname, std::ios::binary);
        fout.exceptions(std::ofstream::failbit); // a failed write throws
        write_zeros(fout, gguf_get_meta_size(ctx_outs[cur_split].get()));
    };

    if (!params->dry_run) {
        new_ofstream(0);
    }

    size_t total_size_org = 0;
    size_t total_size_new = 0;
    const double MiB = 1024.0 * 1024.0;

    for (size_t i = 0; i < tensors.size(); ++i) {
        if (params->abort_callback && params->abort_callback(params->abort_callback_data)) {
            throw std::runtime_error("interrupted");
        }
        const auto & weight = *tensors[i];
        const auto & tm     = metadata[i];
        const ggml_tensor * tensor = weight.tensor;

        if (!params->dry_run && params->keep_split && weight.idx != cur_split) {
            close_ofstream();
            new_ofstream(weight.idx);
        }

        const auto load_range = [&](size_t offs, size_t size) {
            if (!ml.use_mmap && read_data.size() < size) {
                read_data.resize(size);
            }
            return ml.load_data_range(weight, offs, size, read_data.data());
        };

        LLAMA_LOG_INFO("[%4d/%4d] %-36s - [%s], type = %6s, ",
            (int) i + 1, ml.n_tensors, ggml_get_name(tensor), llama_format_tensor_shape(tensor).c_str(), ggml_type_name(tensor->type));

        const size_t    tensor_size = ggml_nbytes(tensor);
        const ggml_type new_type    = tm.target_type;
        const bool      quantize    = tensor->type != new_type;
        const int64_t   n_per_row   = tensor->ne[0];
        const size_t    row_size    = ggml_row_size(tensor->type, n_per_row);

        size_t new_size = tensor_size;

        if (params->dry_run) {
            if (quantize) {
                new_size = ggml_nrows(tensor) * ggml_row_size(new_type, n_per_row);
                LLAMA_LOG_INFO("size = %.2f MiB -> %.2f MiB (%s)\n", tensor_size/MiB, new_size/MiB, ggml_type_name(new_type));
                will_require_imatrix = will_require_imatrix || tm.requires_imatrix;
            } else {
                LLAMA_LOG_INFO("size = %.2f MiB\n", new_size/MiB);
            }
        } else if (!quantize) {
            LLAMA_LOG_INFO("size = %.2f MiB\n", tensor_size/MiB);

            // copied in slabs of whole rows, which load_data_range() can validate
            const size_t slab_size = std::max(row_size, max_buf_size / row_size * row_size);
            for (size_t offs = 0; offs < tensor_size; offs += slab_size) {
                const size_t size = std::min(slab_size, tensor_size - offs);
                fout.write((const char *) load_range(offs, size), size);
            }
        } else {
            const int tensor_n = (int) tensor->ne[0] * (int) tensor->ne[2] * (int) tensor->ne[3];

            const float * imatrix = nullptr;
            if (values_data) {
                const auto it = values_data->find(tm.remapped_imatrix_name);
                if (it == values_data->end()) {
                    LLAMA_LOG_INFO("\n====== %s: did not find imatrix data for %s\n", __func__, tensor->name);
                } else if (it->second.size() == (size_t) tensor->ne[0] * tensor->ne[2] * tensor->ne[3]) {
                    imatrix = it->second.data();
                } else {
                    LLAMA_LOG_INFO("\n====== %s: imatrix size %d is different from tensor size %d for %s\n", __func__,
                        (int) it->second.size(), tensor_n, tensor->name);

                    // Happens for an old model with split expert tensors and a newer imatrix. Most of the model
                    // would silently be quantized without imatrix, so this is an error, except for the token
                    // embeddings, where the sizes never match.
                    if (!tensor_name_match_token_embd(tensor->name)) {
                        throw std::runtime_error(format("imatrix size %d is different from tensor size %d for %s",
                            (int) it->second.size(), tensor_n, tensor->name));
                    }
                }
            }
            if (!imatrix && tm.requires_imatrix) {
                LLAMA_LOG_ERROR("\n\n============================================================\n");
                LLAMA_LOG_ERROR("Missing importance matrix for tensor %s in a very low-bit quantization\n", tensor->name);
                LLAMA_LOG_ERROR("The result will be garbage, so bailing out\n");
                LLAMA_LOG_ERROR("============================================================\n\n");
                throw std::runtime_error(format("Missing importance matrix for tensor %s in a very low-bit quantization", tensor->name));
            }

            if (ggml_is_quantized(tensor->type) && !params->allow_requantize) {
                throw std::runtime_error(format("requantizing from type %s is disabled", ggml_type_name(tensor->type)));
            }

            LLAMA_LOG_INFO("converting to %7s ", ggml_type_name(new_type));
            fflush(stdout);

            const bool    is_f32       = tensor->type == GGML_TYPE_F32;
            const int64_t nrows_total  = ggml_nrows(tensor);
            const size_t  row_size_dst = ggml_row_size(new_type, n_per_row);

            const size_t  bytes_per_row = row_size + row_size_dst + (is_f32 ? 0 : n_per_row * sizeof(float));
            const int64_t nrows_slab    = std::max<int64_t>(1, std::min<int64_t>(nrows_total, max_buf_size / bytes_per_row));

            // the values a thread quantizes at a time: whole rows, at least 32 * 512 values
            const int64_t min_chunk_size = 32 * 512;
            const int64_t chunk_size     = n_per_row >= min_chunk_size ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1) / n_per_row);

            new_size = 0;
            for (int64_t ir = 0; ir < nrows_total; ir += nrows_slab) {
                const int64_t nrows_cur     = std::min(nrows_slab, nrows_total - ir);
                const int64_t nelements_cur = nrows_cur * n_per_row;

                const void * src = load_range(ir * row_size, nrows_cur * row_size);
                const float * f32_data = (const float *) src;
                if (!is_f32) {
                    if (f32_conv_buf.size() < (size_t) nelements_cur) {
                        f32_conv_buf.resize(nelements_cur);
                    }
                    f32_data = (const float *) f32_conv_buf.data();
                    llama_tensor_dequantize_impl(tensor->type, src, (float *) f32_conv_buf.data(), nelements_cur, nthread);
                }

                if (work.size() < nrows_cur * row_size_dst) {
                    work.resize(nrows_cur * row_size_dst);
                }

                const int64_t nchunk      = (nelements_cur + chunk_size - 1) / chunk_size;
                const int     nthread_use = nthread > 1 ? (int) std::max<int64_t>(1, std::min<int64_t>(nthread, nchunk)) : 1;

                const size_t size_cur = llama_tensor_quantize_impl(new_type, f32_data, work.data(), chunk_size, ir, nrows_cur,
                    tensor->ne[1], n_per_row, imatrix, nthread_use);
                fout.write((const char *) work.data(), size_cur);
                new_size += size_cur;
            }
            LLAMA_LOG_INFO("size = %.2f MiB -> %.2f MiB\n", tensor_size/MiB, new_size/MiB);
        }

        total_size_org += tensor_size;
        total_size_new += new_size;

        if (!params->dry_run) {
            auto * ctx = ctx_outs[cur_split].get();
            gguf_set_tensor_type(ctx, tm.name.c_str(), new_type);
            GGML_ASSERT(gguf_get_tensor_size(ctx, gguf_find_tensor(ctx, tm.name.c_str())) == new_size);

            write_zeros(fout, GGML_PAD(new_size, GGUF_DEFAULT_ALIGNMENT) - new_size);

            if (ml.use_mmap) {
                ml.unmap_weight(weight);
            }
        }
    }

    if (!params->dry_run) {
        close_ofstream();
    }

    LLAMA_LOG_INFO("%s: model size  = %8.2f MiB (%7.4f BPW)\n", __func__, total_size_org/MiB, total_size_org*8.0/ml.n_elements);
    LLAMA_LOG_INFO("%s: quant size  = %8.2f MiB (%7.4f BPW)\n", __func__, total_size_new/MiB, total_size_new*8.0/ml.n_elements);

    if (!params->imatrix && params->dry_run && will_require_imatrix) {
        LLAMA_LOG_WARN("%s: WARNING: dry run completed successfully, but actually completing this quantization will require an imatrix!\n", __func__);
    }

    if (qs.n_fallback > 0) {
        LLAMA_LOG_WARN("%s: WARNING: %d of %d tensor(s) required fallback quantization\n", __func__, qs.n_fallback, ml.n_tensors);
    }
}

llama_model_quantize_params llama_model_quantize_default_params() {
    llama_model_quantize_params result = {};
    result.ftype                  = LLAMA_FTYPE_MOSTLY_Q8_0;
    result.output_tensor_type     = GGML_TYPE_COUNT;
    result.token_embedding_type   = GGML_TYPE_COUNT;
    result.quantize_output_tensor = true;
    result.max_buf_size           = LLAMA_QUANT_MAX_BUF_SIZE;
    result.target_bpw             = -1.0f;
    result.target_size            = -1;
    return result;
}

uint32_t llama_model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params) {
    try {
        llama_model_quantize_impl(fname_inp, fname_out, params);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to quantize: %s\n", __func__, err.what());
        return 1;
    }
    return 0;
}

//
// the test hooks of llama-ext.h
//

quantize_state_impl * llama_quant_init(const llama_model * model, const llama_model_quantize_params * params) {
    return new quantize_state_impl(*model, params);
}

void llama_quant_free(const quantize_state_impl * qs) {
    delete qs;
}

llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc) {
    const llm_arch arch = llm_arch_from_string(desc->architecture);
    llama_model * model = llama_model_create(arch, llama_model_default_params());
    model->arch = arch;

    // the only size class the type selection looks at
    if (arch == LLM_ARCH_LLAMA && desc->n_layer == 80 && desc->n_head != desc->n_head_kv) {
        model->type = LLM_TYPE_70B;
    }

    GGML_ASSERT(desc->n_layer > 0 && desc->n_layer <= LLAMA_MAX_LAYERS);
    auto & hparams = model->hparams;
    hparams.n_embd             = desc->n_embd;
    hparams.n_embd_head_k_full = desc->n_embd_head_k;
    hparams.n_embd_head_v_full = desc->n_embd_head_v;
    hparams.n_layer_all        = desc->n_layer;
    hparams.n_expert           = desc->n_expert;
    std::fill_n(hparams.n_head_arr.begin(),    desc->n_layer, desc->n_head);
    std::fill_n(hparams.n_head_kv_arr.begin(), desc->n_layer, desc->n_head_kv);
    std::fill_n(hparams.n_ff_arr.begin(),      desc->n_layer, desc->n_ff);

    return model;
}

bool llama_quant_tensor_allows_quantization(const quantize_state_impl * qs, const ggml_tensor * tensor) {
    return tensor_allows_quantization(qs->params, qs->model.arch, tensor);
}

void llama_quant_compute_types(quantize_state_impl * qs, llama_ftype ftype, ggml_tensor ** tensors, ggml_type * result_types, size_t n_tensors) {
    qs->n_attention_wv = qs->n_ffn_down = qs->n_ffn_gate = qs->n_ffn_up = 0;
    qs->i_attention_wv = qs->i_ffn_down = qs->i_ffn_gate = qs->i_ffn_up = 0;
    qs->n_fallback          = 0;
    qs->has_imatrix         = false;
    qs->has_tied_embeddings = true;

    std::vector<tensor_metadata> metadata(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        metadata[i].name = ggml_get_name(tensors[i]);
    }
    qs->count_roles(metadata);

    const ggml_type default_type = llama_ftype_get_default_type(ftype);
    for (size_t i = 0; i < n_tensors; i++) {
        result_types[i] = llama_tensor_get_type(*qs, ftype, tensors[i], default_type, metadata[i]);
    }
}
