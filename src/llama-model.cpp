#include "llama-model.h"

#include "llama-arch.h"
#include "llama-cparams.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

// The model definitions: X(architecture, name of its class after llama_model_, RoPE type).
// llama_model_rope_type() has the architectures whose RoPE type also depends on the hparams.
#define LLM_MODELS(X) \
    X(CLIP, clip, NONE) X(LLAMA, llama, NORM) X(LLAMA4, llama4, NORM) X(LLAMA_EMBED, llama_embed, NORM) \
    X(MAINCODER, maincoder, NORM) X(MAION_CODER, maion_coder, NEOX) X(TALKIE, talkie, NEOX) X(DECI, deci, NORM) \
    X(BAICHUAN, baichuan, NORM) X(FALCON, falcon, NEOX) X(GROK, grok, NEOX) X(STARCODER, starcoder, NONE) \
    X(REFACT, refact, NONE) X(BERT, bert, NEOX) X(JINA_BERT_V2, jina_bert_v2, NONE) \
    X(JINA_BERT_V3, jina_bert_v3, NEOX) X(NOMIC_BERT, nomic_bert, NEOX) X(NOMIC_BERT_MOE, nomic_bert_moe, NEOX) \
    X(MODERN_BERT, modern_bert, NEOX) X(NEO_BERT, neo_bert, NORM) X(EUROBERT, eurobert, NEOX) X(BLOOM, bloom, NONE) \
    X(MPT, mpt, NONE) X(STABLELM, stablelm, NEOX) X(MELLUM, mellum, NEOX) X(NANBEIGE, nanbeige, NORM) \
    X(QWEN, qwen, NEOX) X(QWEN2, qwen2, NEOX) X(DREAM, dream, NEOX) X(LLADA, llada, NORM) \
    X(LLADA_MOE, llada_moe, NEOX) X(RND1, rnd1, NEOX) X(QWEN2VL, qwen2vl, MROPE) X(QWEN2MOE, qwen2moe, NEOX) \
    X(SENSENOVA_U1, sensenova_u1, MROPE) X(QWEN3, qwen3, NEOX) X(FLINT, flint, NEOX) X(QWEN3MOE, qwen3moe, NEOX) \
    X(QWEN3VL, qwen3vl, IMROPE) X(QWEN3VLMOE, qwen3vlmoe, IMROPE) X(QWEN3TTS, qwen3tts, IMROPE) \
    X(POCKETTTS, pockettts, NORM) X(MOSHI, moshi, NORM) X(ZONOS3, zonos3, NORM) X(KOKORO, kokoro, NONE) \
    X(TINY_VOCA, tiny_voca, NORM) X(PHI2, phi2, NEOX) X(PHI3, phi3, NEOX) X(PHIMOE, phimoe, NEOX) \
    X(PLAMO, plamo, NEOX) X(PLAMO2, plamo2, NEOX) X(PLAMO3, plamo3, NEOX) X(GPT2, gpt2, NONE) \
    X(CODESHELL, codeshell, NEOX) X(ORION, orion, NEOX) X(INTERNLM2, internlm2, NORM) X(MINICPM3, minicpm3, NEOX) \
    X(GEMMA, gemma, NEOX) X(GEMMA2, gemma2, NEOX) X(GEMMA3, gemma3, NEOX) X(GEMMA3N, gemma3n, NEOX) \
    X(GEMMA4, gemma4, NEOX) X(GEMMA4_ASSISTANT, gemma4_assistant, NEOX) X(GEMMA_EMBEDDING, gemma_embedding, NEOX) \
    X(GEMMA_EMBEDDING2, gemma_embedding2, NEOX) X(STARCODER2, starcoder2, NEOX) X(MAMBA, mamba, NONE) \
    X(MAMBA2, mamba2, NONE) X(MAPLE, maple, NEOX) X(JAMBA, jamba, NONE) X(XVERSE, xverse, NORM) \
    X(COMMAND_R, command_r, NORM) X(COHERE2, cohere2, NORM) X(COHERE2MOE, cohere2moe, NORM) X(DBRX, dbrx, NEOX) \
    X(OLMO, olmo, NORM) X(OLMO2, olmo2, NEOX) X(OLMOE, olmoe, NEOX) X(MUSE_GLIMMER, muse_glimmer, NORM) \
    X(MUSE_SPARK, muse_spark, NORM) X(OPENELM, openelm, NEOX) X(GPTNEOX, gptneox, NEOX) X(ARCTIC, arctic, NORM) \
    X(DEEPSEEK, deepseek, NORM) X(DEEPSEEK2, deepseek2, NORM) X(DEEPSEEK2OCR, deepseek2ocr, NORM) \
    X(DEEPSEEK32, deepseek32, NORM) X(DOTS3NOTE, dots3note, NORM) X(DEEPSEEK4, deepseek4, NORM) \
    X(DEEPSEEK41, deepseek41, NORM) X(XING4_0, xing4_0, NORM) X(GLM_DSA, glm_dsa, NORM) X(MISTRAL4, mistral4, NORM) \
    X(MISTRAL_LARGE4, mistral_large4, NORM) X(CHATGLM, chatglm, NORM) X(GLM4, glm4, NORM) \
    X(GLM4_MOE, glm4_moe, NEOX) X(BITNET, bitnet, NEOX) X(T5, t5, NONE) X(T5ENCODER, t5encoder, NONE) \
    X(JAIS, jais, NONE) X(JAIS2, jais2, NEOX) X(NEMOTRON, nemotron, NEOX) X(NEMOTRON_H, nemotron_h, NONE) \
    X(NEMOTRON_H_MOE, nemotron_h_moe, NONE) X(METIS16, metis16, NONE) X(EXAONE, exaone, NEOX) \
    X(EXAONE4, exaone4, NEOX) X(EXAONE_MOE, exaone_moe, NEOX) X(RWKV6, rwkv6, NONE) X(RWKV6QWEN2, rwkv6qwen2, NONE) \
    X(RWKV7, rwkv7, NONE) X(ARWKV7, arwkv7, NONE) X(GRANITE, granite, NORM) X(GRANITE_MOE, granite_moe, NORM) \
    X(GRANITE_SWITCH, granite_switch, NORM) X(MINICPM, minicpm, NORM) X(GRANITE_HYBRID, granite_hybrid, NORM) \
    X(GRANITE_SWA, granite_swa, NORM) X(CHAMELEON, chameleon, NORM) X(WAVTOKENIZER_DEC, wavtokenizer_dec, NONE) \
    X(PLM, plm, NORM) X(BAILINGMOE, bailingmoe, NORM) X(BAILINGMOE2, bailingmoe2, NEOX) \
    X(BAILINGMOE3, bailingmoe3, NORM) X(SEED_OSS, seed_oss, NEOX) X(DOTS1, dots1, NEOX) X(ARCEE, arcee, NORM) \
    X(AFMOE, afmoe, NEOX) X(LAGUNA, laguna, NEOX) X(RICURSIVE, ricursive, NEOX) X(ERNIE4_5, ernie4_5, NORM) \
    X(ERNIE4_5_MOE, ernie4_5_moe, NORM) X(PADDLEOCR, paddleocr, MROPE) X(HUNYUAN_MOE, hunyuan_moe, NEOX) \
    X(HUNYUAN_VL, hunyuan_vl, NEOX) X(HUNYUAN_DENSE, hunyuan_dense, NEOX) X(HY_V3, hy_v3, NEOX) \
    X(HY_V4, hy_v4, NORM) X(HY_V4_FLASH, hy_v4_flash, NORM) X(SMOLLM3, smollm3, NORM) \
    X(OPENAI_MOE, openai_moe, NEOX) X(FALCON_H1, falcon_h1, NEOX) X(INKLING2, inkling2, NONE) \
    X(INKLING2_LOOP, inkling2_loop, NONE) X(LFM2, lfm2, NEOX) X(LFM2MOE, lfm2moe, NEOX) X(LFM3, lfm3, NEOX) \
    X(ZAYA1, zaya1, NEOX) X(SMALLTHINKER, smallthinker, NEOX) X(GROVEMOE, grovemoe, NEOX) X(APERTUS, apertus, NEOX) \
    X(MINIMAX_01, minimax_01, NEOX) X(MINIMAX_M2, minimax_m2, NEOX) X(MINIMAX_M3, minimax_m3, NEOX) \
    X(HRM_TEXT, hrm_text, NEOX) X(BEAM, beam, NEOX) X(LIMITE, limite, NORM) X(COGVLM, cogvlm, NEOX) \
    X(PANGU_EMBED, pangu_embed, NEOX) X(QWEN3NEXT, qwen3next, NEOX) X(QWEN35, qwen35, IMROPE) \
    X(QWEN35MOE, qwen35moe, IMROPE) X(CLEF, clef, IMROPE) X(VLLM_DECISION2, vllm_decision2, NEOX) \
    X(CLOVER_MOE, clover_moe, NEOX) X(QWEN4EXP, qwen4exp, IMROPE) X(MISTRAL3, mistral3, NORM) \
    X(EAGLE3, eagle3, NORM) X(DFLASH, dflash, NEOX) X(MIMO2, mimo2, NEOX) X(KIMI_LINEAR, kimi_linear, NONE) \
    X(KIMI_K3, kimi_k3, NONE) X(KIMI_K31, kimi_k31, NONE) X(RAON1_MINI, raon1_mini, NONE) \
    X(GLM5_NEXT, glm5_next, NONE) X(STEP35, step35, NEOX) X(SPARK2_5, spark2_5, NEOX) \
    X(K2_HORIZON, k2_horizon, NEOX) X(KOLIBRI1, kolibri1, NEOX) X(DOMYN_EDGE, domyn_edge, NEOX)

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    std::unique_ptr<llama_model> model;
    switch (arch) {
#define LLM_MODEL_NEW(id, cls, rope) case LLM_ARCH_##id: model.reset(new llama_model_##cls(params)); break;
        LLM_MODELS(LLM_MODEL_NEW)
#undef LLM_MODEL_NEW
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

    model->arch = arch;
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
        throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
    }

    return model.release();
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    const llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

namespace {

// What its name says about a tensor that is split across the devices of a meta device.
enum split_kind {
    SK_OTHER,
    SK_Q_W, SK_KV_W, SK_V_EXPS_W, SK_QKV_W, SK_QKV_GATE_W, SK_Q_B, SK_KV_B, SK_QKV_B, SK_QK_NORM,
    SK_SINKS, SK_GATE_W, SK_GATE_B, SK_OUT_W, SK_OUT_B, SK_OUT_LORA_A, SK_OUT_LORA_B, SK_Q_LORA_B, SK_KV_LORA_B,
    SK_SSM_DT, SK_SSM_A, SK_SSM_ALPHA, SK_SSM_BETA, SK_SSM_BA, SK_SSM_BA_CAT, SK_SSM_CONV1D, SK_SSM_OUT_W,
    SK_KDA_CONV1D, SK_KDA_GATE_B,
    SK_FFN_UP_W, SK_FFN_UP_B, SK_FFN_GATE_W, SK_FFN_GATE_B, SK_FFN_GATE_UP_W, SK_FFN_DOWN_W, SK_FFN_DOWN_B,
    SK_FFN_DOWN_EXPS_B, SK_FFN_UP_SHEXP_W, SK_FFN_GATE_SHEXP_W, SK_FFN_DOWN_SHEXP_W,
    SK_KV_CACHE, SK_IDX_CACHE, SK_DSV4_STATE, SK_R_CACHE, SK_PLE_R_CACHE, SK_S_CACHE, SK_SPK_CACHE, SK_SPV_CACHE,
    SK_SPGB_CACHE,
    SK_OUTPUT_W, SK_OUTPUT_B,
};

}

static split_kind split_kind_of(const std::string & name) {
    using patterns = std::vector<std::pair<split_kind, std::regex>>;

    // a name matches at most one pattern; these follow "blk.<layer>."
    static const patterns of_block = [] {
        const std::pair<split_kind, const char *> names[] = {
            { SK_Q_W,              "attn_q.weight"               },
            { SK_KV_W,             "attn_(k|v).weight"           },
            { SK_V_EXPS_W,         "attn_v_exps.weight"          },
            { SK_QKV_W,            "attn_qkv.weight"             },
            { SK_QKV_GATE_W,       "attn_qkv_gate.weight"        },
            { SK_Q_B,              "attn_q\\.bias"               },
            { SK_KV_B,             "attn_(k|v)\\.bias"           },
            { SK_QKV_B,            "attn_qkv.bias"               },
            { SK_QK_NORM,          "attn_(q|k)_norm\\.weight"    },
            { SK_SINKS,            "attn_sinks.weight"           },
            { SK_GATE_W,           "attn_gate.weight"            },
            { SK_GATE_B,           "attn_gate\\.bias"            },
            { SK_OUT_W,            "attn_output.weight"          },
            { SK_OUT_B,            "attn_output.bias"            },
            { SK_OUT_LORA_A,       "attn_output_a\\.weight"      },
            { SK_OUT_LORA_B,       "attn_output_b\\.weight"      },
            { SK_Q_LORA_B,         "attn_q_b\\.weight"           },
            { SK_KV_LORA_B,        "attn_(k|v)_b\\.weight"       },
            { SK_SSM_DT,           "ssm_dt.bias"                 },
            { SK_SSM_A,            "ssm_a"                       },
            { SK_SSM_ALPHA,        "ssm_alpha.weight"            },
            { SK_SSM_BETA,         "ssm_beta.weight"             },
            { SK_SSM_BA,           "ssm_ba.weight"               },
            { SK_SSM_BA_CAT,       "ssm_beta_alpha.weight"       },
            { SK_SSM_CONV1D,       "ssm_conv1d.weight"           },
            { SK_SSM_OUT_W,        "ssm_out.weight"              },
            { SK_KDA_CONV1D,       "ssm_conv1d_(q|k|v)\\.weight" },
            { SK_KDA_GATE_B,       "ssm_(f|g)_b\\.weight"        },
            { SK_FFN_UP_W,         "ffn_up(_exps)?.weight"       },
            { SK_FFN_UP_B,         "ffn_up(_exps)?.bias"         },
            { SK_FFN_GATE_W,       "ffn_gate(_exps)?.weight"     },
            { SK_FFN_GATE_B,       "ffn_gate(_exps)?.bias"       },
            { SK_FFN_GATE_UP_W,    "ffn_gate_up(_exps)?.weight"  },
            { SK_FFN_DOWN_W,       "ffn_down(_exps)?.weight"     },
            { SK_FFN_DOWN_B,       "ffn_down.bias"               },
            { SK_FFN_DOWN_EXPS_B,  "ffn_down_exps.bias"          },
            { SK_FFN_UP_SHEXP_W,   "ffn_up_shexp.weight"         },
            { SK_FFN_GATE_SHEXP_W, "ffn_gate_shexp.weight"       },
            { SK_FFN_DOWN_SHEXP_W, "ffn_down_shexp.weight"       },
        };
        patterns res;
        for (const auto & [kind, pattern] : names) {
            res.emplace_back(kind, std::string("blk\\.\\d*\\.") + pattern);
        }
        return res;
    }();
    static const patterns of_other = {
        { SK_KV_CACHE,    std::regex("cache_(k|v)_l\\d*")                         },
        { SK_IDX_CACHE,   std::regex("cache_idx_(k|v)_l\\d*")                     },
        { SK_DSV4_STATE,  std::regex("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*") },
        { SK_R_CACHE,     std::regex("cache_r_l\\d*")                             },
        { SK_PLE_R_CACHE, std::regex("cache_ple_r_l\\d*")                         },
        { SK_S_CACHE,     std::regex("cache_s_l\\d*")                             },
        { SK_SPK_CACHE,   std::regex("cache_spk_l\\d*")                           },
        { SK_SPV_CACHE,   std::regex("cache_spv_l\\d*")                           },
        { SK_SPGB_CACHE,  std::regex("cache_spgb_l\\d*")                          },
        { SK_OUTPUT_W,    std::regex("output\\.weight")                           },
        { SK_OUTPUT_B,    std::regex("output\\.bias")                             },
    };

    for (const auto & [kind, re] : name.compare(0, 4, "blk.") == 0 ? of_block : of_other) {
        if (std::regex_match(name, re)) {
            return kind;
        }
    }
    return SK_OTHER;
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const auto * ud = (const llama_meta_device_get_split_state_userdata *) userdata;

    const llama_model &   model   = *ud->model;
    const llama_hparams & hparams = model.hparams;
    const llm_arch        arch    = model.arch;
    const size_t          n_dev   = ud->n_devices;
    const std::string     name    = tensor->name;

    const auto AXIS_0   = GGML_BACKEND_SPLIT_AXIS_0;
    const auto AXIS_1   = GGML_BACKEND_SPLIT_AXIS_1;
    const auto AXIS_2   = GGML_BACKEND_SPLIT_AXIS_2;
    const auto MIRRORED = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    const auto PARTIAL  = GGML_BACKEND_SPLIT_AXIS_PARTIAL;

    // a scale with one value per output channel follows ne[1] of its weight, so it is split along ne[0] where the
    // weight is split along ne[1]
    if (name.size() >= 6 && name.compare(name.size() - 6, 6, ".scale") == 0) {
        const ggml_tensor * w = model.get_tensor((name.substr(0, name.size() - 6) + ".weight").c_str());
        if (w != nullptr) {
            ggml_backend_meta_split_state res = llama_meta_device_get_split_state(w, userdata);
            if (res.axis == AXIS_1 && tensor->ne[0] == w->ne[1]) {
                res.axis = AXIS_0;
                return res;
            }
        }
        return {MIRRORED, {0}, {1}, 1};
    }

    const split_kind kind = split_kind_of(name);

    const bool is_dsv4 = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
        (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = arch == LLM_ARCH_GLM5_NEXT;
    // the Q of a full attention layer is fused with a gate of the same size
    const bool is_q_gate = arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
        arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_QWEN4EXP;
    // gated delta net layers in the layout of Qwen 3 Next or Qwen 3.5; zonos3 has no fused qkv in its attention layers
    const bool is_gdn = is_q_gate || arch == LLM_ARCH_ZONOS3;

    struct split_rule {
        ggml_backend_meta_split_axis axis;
        // tensor of the same block whose type gives the block size of the split, "" for the tensor itself
        const char * ref     = "";
        const char * ref_alt = ""; // taken if the block has no ref
    };

    const auto get_rule = [&]() -> split_rule {
        if (is_dsv4) {
            switch (kind) {
                case SK_KV_CACHE:
                case SK_DSV4_STATE: return {MIRRORED};
                case SK_SINKS:      return {AXIS_0, "attn_output_a.weight"};
                case SK_Q_LORA_B:   return {AXIS_1, "attn_output_a.weight"};
                case SK_OUT_LORA_A: return {AXIS_2};
                case SK_OUT_LORA_B: return {AXIS_0};
                default:            break;
            }
        }
        if (is_glm5_next) {
            switch (kind) {
                case SK_KV_CACHE:
                    return {MIRRORED};
                case SK_Q_LORA_B:
                case SK_KDA_GATE_B:
                case SK_SSM_BETA:
                    return {AXIS_1, "attn_output.weight"};
                case SK_KV_LORA_B:
                case SK_KDA_CONV1D:
                    return {AXIS_2, "attn_output.weight"};
                case SK_SSM_DT:
                case SK_SSM_A:
                case SK_R_CACHE:
                case SK_S_CACHE:
                case SK_SPK_CACHE:
                case SK_SPV_CACHE:
                case SK_SPGB_CACHE:
                    return {AXIS_0, "attn_output.weight"};
                default:
                    break;
            }
        }
        if (is_dsv4 || is_glm5_next) {
            switch (kind) {
                case SK_FFN_UP_SHEXP_W:
                case SK_FFN_GATE_SHEXP_W: return {AXIS_1, "ffn_down_shexp.weight"};
                case SK_FFN_DOWN_SHEXP_W: return {AXIS_0, "ffn_down_shexp.weight"};
                default:                  break;
            }
        }
        switch (kind) {
            case SK_Q_W:
            case SK_KV_W:
            case SK_QKV_W:
            case SK_QKV_GATE_W:
            case SK_GATE_W:
                return {AXIS_1, "attn_output.weight", "ssm_out.weight"};
            case SK_Q_B:
            case SK_KV_B:
            case SK_QKV_B:
                return {AXIS_0, "attn_output.weight", "ssm_out.weight"};
            case SK_V_EXPS_W: // {n_embd, n_embd_v_gqa, n_expert}: the experts give V and are split like attn_v
                return {AXIS_1, "attn_output.weight"};
            case SK_QK_NORM:
                return {tensor->ne[1] == 1 ? MIRRORED : AXIS_1, "attn_output.weight"};
            case SK_KV_CACHE:
            case SK_SINKS:
            case SK_GATE_B:
                return {AXIS_0, "attn_output.weight"};
            case SK_OUT_W:
            case SK_SSM_OUT_W:
                return {AXIS_0};
            case SK_SSM_DT:
            case SK_SSM_A:
                return {AXIS_0, "ssm_out.weight"};
            case SK_SSM_ALPHA:
            case SK_SSM_BETA:
            case SK_SSM_BA:
            case SK_SSM_BA_CAT:
            case SK_SSM_CONV1D:
                return {AXIS_1, "ssm_out.weight"};
            case SK_R_CACHE:
            case SK_S_CACHE:
            case SK_SPK_CACHE:
            case SK_SPV_CACHE:
            case SK_SPGB_CACHE:
                // the shortconv block of the LFM models runs mirrored, and its conv state with it
                if (arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3) {
                    return {MIRRORED};
                }
                return {AXIS_0, "ssm_out.weight"};
            case SK_FFN_UP_W:
            case SK_FFN_GATE_W:
            case SK_FFN_GATE_UP_W:
                return {AXIS_1, "ffn_down.weight", "ffn_down_exps.weight"};
            case SK_FFN_UP_B:
            case SK_FFN_GATE_B:
            case SK_FFN_DOWN_W:
                return {AXIS_0, "ffn_down.weight", "ffn_down_exps.weight"};
            case SK_FFN_DOWN_EXPS_B:
                return {PARTIAL, "ffn_down_exps.weight"};
            case SK_OUTPUT_W:
                return {is_dsv4 ? MIRRORED : AXIS_1};
            case SK_OUTPUT_B:
                GGML_ASSERT(model.get_tensor("output.weight") != nullptr);
                return {AXIS_0};
            default:
                // among them the indexer cache, whose single key head has mirrored projections, and the PLE
                // history, which every device needs whole for the mirrored conv
                return {MIRRORED};
        }
    };

    split_rule          rule     = {MIRRORED};
    uint32_t            il       = 0;
    size_t              rotation = 0; // the device that the rounding of the slices starts with
    const ggml_tensor * ref      = tensor;

    // HRM_TEXT and METIS16 alias cache slots, which no split can hold: all their tensors are mirrored
    if (arch != LLM_ARCH_HRM_TEXT && arch != LLM_ARCH_METIS16) {
        rule = get_rule();

        // the rotation counts only the earlier layers of the same type: with all layers, a layer pattern whose
        // period divides the number of devices would give every layer of one type the same rotation
        const auto n_layers_alike = [&](size_t layer) {
            size_t n = 0;
            for (size_t i = 0; i < layer; i++) {
                n += hparams.is_recr(i) == hparams.is_recr(layer) && hparams.is_swa(i) == hparams.is_swa(layer);
            }
            return n;
        };

        std::string prefix;
        if (name.compare(0, 4, "blk.") == 0) {
            const size_t end = name.find('.', 4);
            GGML_ASSERT(end != std::string::npos);
            prefix = name.substr(0, end + 1);
            il     = std::stoull(name.substr(4));
            // attention heads are on the device of the KV that they read
            const bool is_attn = name.compare(prefix.size(), 5, "attn_") == 0;
            rotation = n_layers_alike(is_attn ? hparams.kv_source(il) : il) % n_dev;
        } else if (name.compare(0, 6, "cache_") == 0) {
            const size_t pos = name.find("_l", 6);
            GGML_ASSERT(pos != std::string::npos);
            il       = std::stoull(name.substr(pos + 2));
            prefix   = "blk." + std::to_string(il) + ".";
            rotation = n_layers_alike(il) % n_dev;
        } else {
            rotation = hparams.n_layer() % n_dev;
        }

        if (*rule.ref) {
            ref = model.get_tensor((prefix + rule.ref).c_str());
            if (ref == nullptr) {
                GGML_ASSERT(*rule.ref_alt);
                ref = model.get_tensor((prefix + rule.ref_alt).c_str());
            }
            GGML_ASSERT(ref != nullptr);
        }
    }

    using segments_t = std::vector<std::pair<int64_t, uint32_t>>; // size along the axis, repetitions

    // A tensor fused from several tensors is split segment by segment, see ggml_backend_meta_split_state.
    const auto get_segments = [&](const int64_t ne) -> segments_t {
        const auto blocks_of = [&](int64_t size) -> segments_t {
            GGML_ASSERT(ne % size == 0);
            return {{size, uint32_t(ne / size)}};
        };

        if (is_glm5_next) {
            const auto kda_d_inner = [&]() -> int64_t { return hparams.n_head(il) * hparams.n_embd_head_kda; };
            if (kind == SK_R_CACHE) {
                // the q, k and v windows of the conv state, one after the other
                const int64_t d_inner         = kda_d_inner();
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
                if (ne != 3*conv_state_size) {
                    // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                    GGML_ASSERT(ne % (3*d_inner) == 0);
                    return {{d_inner, uint32_t(ne / d_inner)}};
                }
                return {{conv_state_size, 3}};
            }
            if (kind == SK_SPK_CACHE || kind == SK_SPV_CACHE || kind == SK_SPGB_CACHE) {
                // pending inputs of the replay, per token: k [S_k, H], v [S_v, H], the gates [S_v, H] and the betas
                return blocks_of(kda_d_inner());
            }
        }

        if (is_gdn) {
            if (!hparams.is_recr(il) && (kind == SK_QKV_W || kind == SK_QKV_B)) {
                const int64_t n_embd_q   = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(ne == n_embd_q + 2*n_embd_gqa);
                return {{n_embd_q, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_dim  = hparams.ssm_d_state;
            const int64_t n_k_heads = hparams.ssm_n_group;
            const int64_t n_v_heads = hparams.ssm_dt_rank;
            const int64_t key_dim   = head_dim * n_k_heads;
            const int64_t value_dim = head_dim * n_v_heads;
            const int64_t n_conv_ch = 2*key_dim + value_dim;
            const int64_t n_conv    = hparams.ssm_d_conv - 1;

            // with more V heads than K heads, Qwen 3 Next pairs them as [k0_v0, k0_v1, k1_v2, k1_v3], which is what
            // a plain split gives; the others pair them as [k0_v0, k1_v1, k0_v2, k1_v3], so V is cut into segments
            // of the size of K
            if (arch == LLM_ARCH_QWEN3NEXT) {
                if (kind == SK_QKV_W || kind == SK_SSM_CONV1D) {
                    GGML_ASSERT(ne == n_conv_ch);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (kind == SK_R_CACHE) {
                    // llama_context keeps Qwen 3 Next on snapshots, the replay layouts need the other pairing
                    GGML_ASSERT(ne == n_conv_ch * n_conv);
                    return {{key_dim * n_conv, 2}, {value_dim * n_conv, 1}};
                }
            } else {
                const int64_t ratio = n_v_heads / n_k_heads;
                switch (kind) {
                    case SK_QKV_GATE_W:
                        GGML_ASSERT(ne == 2*key_dim + 2*value_dim);
                        return {{key_dim, uint32_t(2 + 2*ratio)}};
                    case SK_SSM_BA_CAT:
                        GGML_ASSERT(ne == 2*n_v_heads);
                        return {{n_k_heads, uint32_t(2*ratio)}};
                    case SK_QKV_W:
                    case SK_SSM_CONV1D:
                        GGML_ASSERT(ne == n_conv_ch);
                        return {{key_dim, uint32_t(2 + ratio)}};
                    case SK_GATE_W:
                        if (!hparams.is_recr(il)) {
                            break;
                        }
                        [[fallthrough]];
                    case SK_SSM_OUT_W:
                        return {{key_dim, uint32_t(ratio)}};
                    case SK_SSM_DT:
                    case SK_SSM_A:
                    case SK_SSM_ALPHA:
                    case SK_SSM_BETA:
                        return {{n_k_heads, uint32_t(ratio)}};
                    case SK_R_CACHE:
                        if (ne != n_conv_ch * n_conv) {
                            // replay: [channels, window + pending] per cell, every column is a q, k, v block
                            GGML_ASSERT(ne % n_conv_ch == 0);
                            return {{key_dim, uint32_t((2 + ratio) * (ne / n_conv_ch))}};
                        }
                        return {{key_dim * n_conv, uint32_t(2 + ratio)}};
                    case SK_S_CACHE:
                        return {{n_k_heads * head_dim * head_dim, uint32_t(ratio)}};
                    // pending inputs of the replay, per token: k [S_k, H_k], v [S_v, H_v], the gates and betas [H_v]
                    case SK_SPK_CACHE:
                    case SK_SPV_CACHE:
                        return blocks_of(key_dim);
                    case SK_SPGB_CACHE:
                        return blocks_of(n_k_heads);
                    default:
                        break;
                }
            }
            if (kind != SK_FFN_GATE_UP_W) {
                return {{ne, 1}};
            }
        }

        switch (kind) {
            case SK_QKV_W:
            case SK_QKV_B: {
                const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
                const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
                const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(ne == n_embd_q + n_embd_k + n_embd_v);
                if (n_embd_k == n_embd_v) {
                    return {{n_embd_q, 1}, {n_embd_k, 2}};
                }
                // K and V heads of different sizes (MiMo: d_k = 192, d_v = 128) are split apart, so that a device
                // gets whole heads of both
                return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
            }
            case SK_FFN_UP_W:
            case SK_FFN_UP_B: {
                // the "up" tensor of some models (Phi 3) holds up and gate
                const int64_t n_ff = hparams.n_ff(il);
                if (ne == 2*n_ff) {
                    return {{n_ff, 2}};
                }
            } break;
            case SK_FFN_GATE_UP_W: {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(ne == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            default:
                break;
        }
        return {{ne, 1}};
    };

    // The slices of a segment are multiples of its granularity: a device holds whole quantization blocks and whole
    // heads. Rounding the block size up to a power of two lets the faster kernels run.
    const auto get_granularity = [&](const int64_t blck_size, const size_t n_segments) -> std::vector<int64_t> {
        const auto all = [&](int64_t g) { return std::vector<int64_t>(n_segments, g); };
        const auto one = [&](int64_t g) {
            GGML_ASSERT(n_segments == 1);
            return std::vector<int64_t>(1, g);
        };

        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA
            const int64_t head_dim = hparams.n_embd_head_kda;
            const int64_t g_qkv    = std::lcm(std::lcm(blck_size, 128), head_dim);
            switch (kind) {
                case SK_Q_W:
                case SK_KV_W:
                case SK_KDA_CONV1D:
                case SK_KDA_GATE_B:
                case SK_SSM_DT:
                case SK_OUT_W:
                    return all(g_qkv);
                case SK_SSM_A:
                case SK_SSM_BETA:
                    return all(g_qkv / head_dim);
                case SK_R_CACHE: {
                    // replay: the channels come first and a segment is one conv column
                    const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                    const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                    return all(g_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
                }
                case SK_SPK_CACHE:
                case SK_SPV_CACHE:
                case SK_SPGB_CACHE:
                    return all(g_qkv);
                case SK_S_CACHE:
                    return all(g_qkv * head_dim);
                default:
                    break;
            }
        } else if (is_glm5_next) {
            // MLA, with an even number of heads per device: the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t g_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            switch (kind) {
                case SK_Q_LORA_B:  return all(g_head * hparams.n_embd_head_k_mla());
                case SK_KV_LORA_B: return all(g_head);
                case SK_OUT_W:     return all(g_head * hparams.n_embd_head_v_mla());
                default:           break;
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim = hparams.ssm_d_state;
            const int64_t g_qkv    = std::lcm(std::lcm(blck_size, 128), head_dim);
            switch (kind) {
                case SK_QKV_W:
                case SK_QKV_GATE_W:
                case SK_GATE_W:
                case SK_SSM_CONV1D:
                case SK_SSM_OUT_W:
                case SK_SPK_CACHE:
                case SK_SPV_CACHE:
                    return all(g_qkv);
                case SK_SSM_DT:
                case SK_SSM_A:
                case SK_SSM_ALPHA:
                case SK_SSM_BETA:
                case SK_SSM_BA_CAT:
                case SK_SPGB_CACHE:
                    return all(g_qkv / head_dim);
                case SK_SSM_BA:
                    return all(2 * (g_qkv / head_dim));
                case SK_R_CACHE: {
                    // replay: [channels, window + pending], a segment is one conv column
                    const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                    const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                    return all(g_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
                }
                case SK_S_CACHE:
                    return all(g_qkv * head_dim);
                default:
                    break;
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // head sizes like 80: the block size only grows while every device still gets a block
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*n_dev < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t g_q      = std::lcm(n_embd_q, blck_size_perf);
            const int64_t g_q_gate = std::lcm(2*n_embd_q, blck_size_perf);
            const int64_t g_head   = g_q / hparams.n_embd_head_k(il); // tensors with one value per head

            switch (kind) {
                case SK_GATE_B:
                    return one(g_head);
                case SK_SINKS:
                    return one(is_dsv4 ? hparams.n_head(il) / hparams.dsv4_o_group_count : g_head);
                case SK_Q_LORA_B:
                    if (is_dsv4) {
                        // the grouped output projection needs whole groups of heads on a device
                        const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                        return one(n_head_group * hparams.n_embd_head_k(il));
                    }
                    break;
                case SK_OUT_LORA_A:
                    if (is_dsv4) {
                        return one(1);
                    }
                    break;
                case SK_OUT_LORA_B:
                    if (is_dsv4) {
                        // the slices follow the groups of wo_a, and a quantization block cannot lie across two groups
                        GGML_ASSERT(n_segments == 1);
                        GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                        return {hparams.dsv4_o_lora_rank};
                    }
                    break;
                case SK_Q_W:
                case SK_Q_B:
                    return one(is_q_gate ? g_q_gate : g_q);
                case SK_OUT_W:
                    return one(g_head * hparams.n_embd_head_v(il));
                case SK_GATE_W:
                    return one(tensor->ne[1] == hparams.n_head(il) ? g_head : g_q);
                default:
                    break;
            }

            const int64_t g_kv = g_q / n_gqa;
            // V heads of another size than the K heads: V is cut at the same heads as Q and K
            const int64_t g_v  = (g_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            switch (kind) {
                case SK_KV_W:
                case SK_V_EXPS_W:
                case SK_KV_B:
                case SK_KV_CACHE: {
                    const bool is_v = name.find("attn_v") != std::string::npos || name.find("cache_v") != std::string::npos;
                    return one(is_v ? g_v : g_kv);
                }
                case SK_QKV_W:
                case SK_QKV_B:
                    if (is_q_gate) {
                        return {g_q_gate, g_kv};
                    }
                    if (n_segments == 3) {
                        return {g_q, g_kv, g_v};
                    }
                    GGML_ASSERT(n_segments == 2);
                    return {g_q, g_kv};
                default:
                    break;
            }
        }

        switch (kind) {
            case SK_FFN_UP_W:
            case SK_FFN_UP_B:
            case SK_FFN_GATE_W:
            case SK_FFN_GATE_B:
            case SK_FFN_GATE_UP_W:
            case SK_FFN_DOWN_W:
            case SK_FFN_UP_SHEXP_W:
            case SK_FFN_GATE_SHEXP_W:
            case SK_FFN_DOWN_SHEXP_W:
                return one(std::lcm(blck_size, 128));
            default:
                break;
        }

        GGML_ASSERT(n_segments == 1);
        if ((arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) && kind == SK_GATE_W) {
            return {hparams.n_head(il) / hparams.n_head_kv(il)};
        }
        return {1};
    };

    ggml_backend_meta_split_state res = {};
    res.axis = rule.axis;
    if (res.axis >= 0 && res.axis < GGML_MAX_DIMS) {
        // running sums of the shares of the devices, starting at the rotation
        const float * tensor_split = model.tensor_split();
        std::vector<float> shares(n_dev);
        for (size_t j = 0; j < n_dev; j++) {
            shares[j] = tensor_split == nullptr ? 0.0f : tensor_split[(j + rotation) % n_dev];
            if (j > 0) {
                shares[j] += shares[j - 1];
            }
        }

        const int64_t              blck_size   = ggml_blck_size(ref->type);
        const segments_t           segments    = get_segments(tensor->ne[res.axis]);
        const std::vector<int64_t> granularity = get_granularity(blck_size, segments.size());
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t ne_s = segments[is].first;
            const int64_t g_s  = granularity[is];

            int64_t * ne_dev = res.ne + is*n_dev;
            int64_t   low    = 0;
            for (size_t j = 0; j + 1 < n_dev; j++) {
                int64_t high = shares.back() == 0.0f ? ne_s * (j+1)/n_dev : ne_s * shares[j]/shares.back();
                high -= high % g_s;
                ne_dev[(j + rotation) % n_dev] = high - low;
                low = high;
            }
            ne_dev[(n_dev - 1 + rotation) % n_dev] = ne_s - low;
            res.nr[is] = segments[is].second;
        }
        res.n_segments = segments.size();
    } else {
        res.nr[0]      = 1;
        res.n_segments = 1;
        if (res.axis == PARTIAL) {
            // a device has the partial sum over its slice of ref
            GGML_ASSERT(ref != tensor);
            const ggml_backend_meta_split_state src = llama_meta_device_get_split_state(ref, userdata);
            GGML_ASSERT(src.axis >= 0 && src.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < n_dev; j++) {
                for (size_t is = 0; is < src.n_segments; is++) {
                    res.ne[j] += src.ne[is*n_dev + j] * src.nr[is];
                }
            }
        }
    }
    return res;
}

const char * llm_type_name(llm_type type) {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> res = {
            "?B",
#define LLM_TYPE_STRING(id) #id,
            LLM_TYPES(LLM_TYPE_STRING)
#undef LLM_TYPE_STRING
        };
        for (auto & name : res) {
            std::replace(name.begin(), name.end(), '_', '.');
        }
        res[LLM_TYPE_SMALL]         = "0.1B";
        res[LLM_TYPE_MEDIUM]        = "0.4B";
        res[LLM_TYPE_LARGE]         = "0.8B";
        res[LLM_TYPE_XL]            = "1.5B";
        res[LLM_TYPE_10B_128x3_66B] = "10B+128x3.66B";
        res[LLM_TYPE_17B_16E]       = "17Bx16E (Scout)";
        res[LLM_TYPE_17B_128E]      = "17Bx128E (Maverick)";
        return res;
    }();
    return (size_t) type < names.size() ? names[type].c_str() : "?B";
}

static const char * llama_expert_gating_func_name(uint32_t type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:       return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:       return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                          return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,     "none"     },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,   "linear"   },
    { LLAMA_ROPE_SCALING_TYPE_YARN,     "yarn"     },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE, "longrope" },
};

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

template <typename T>
static T enum_from_name(const std::map<T, const char *> & names, const std::string & name, T unknown) {
    for (const auto & [value, value_name] : names) {
        if (name == value_name) {
            return value;
        }
    }
    return unknown;
}

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    static const std::map<std::string, llm_ffn_op_type> types = {
        { "gelu",              LLM_FFN_GEGLU_ERF },
        { "gelu_python",       LLM_FFN_GEGLU_ERF },
        { "gelu_pytorch_tanh", LLM_FFN_GEGLU     },
        { "gelu_new",          LLM_FFN_GEGLU     },
        { "gelu_fast",         LLM_FFN_GEGLU     },
        { "gelu_accurate",     LLM_FFN_GEGLU     },
        { "gelu_python_tanh",  LLM_FFN_GEGLU     },
        { "geglu",             LLM_FFN_GEGLU     },
        { "silu",              LLM_FFN_SWIGLU    },
        { "swish",             LLM_FFN_SWIGLU    },
        { "swiglu",            LLM_FFN_SWIGLU    },
        { "relu",              LLM_FFN_RELU      },
        { "reglu",             LLM_FFN_REGLU     },
    };
    const auto it = types.find(name);
    return it == types.end() ? fallback : it->second;
}

static ggml_backend_dev_t cpu_device(const char * caller) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", caller));
    }
    return dev;
}

static void add_extra_bufts(buft_list_t & buft_list, ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra_bufts == nullptr) {
        return;
    }
    for (ggml_backend_buffer_type_t * buft = get_extra_bufts(dev); buft && *buft; ++buft) {
        buft_list.emplace_back(dev, *buft);
    }
}

// in order of preference: ACCEL devices, a host buffer type of a GPU, the extra buffer types of the CPU, the CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    const auto add_devices = [&](enum ggml_backend_dev_type type) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != type) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU || buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    };

    add_devices(GGML_BACKEND_DEVICE_TYPE_ACCEL);

    // weights in a host buffer of the GPU take less time to transfer when large batches are processed there;
    // the first device that has one stands for all of them
    if (!no_host) {
        for (const auto & dev : devices) {
            if (ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev)) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    if (use_extra_bufts) {
        add_extra_bufts(buft_list, cpu_device(__func__));
    }

    add_devices(GGML_BACKEND_DEVICE_TYPE_CPU);

    return buft_list;
}

// in order of preference: the split buffer type for LLAMA_SPLIT_MODE_ROW, the buffer type of the device, its extra ones
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        auto split_buffer_type = (ggml_backend_split_buffer_type_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (split_buffer_type == nullptr) {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
        size_t dev_index = 0;
        while (dev_index < ggml_backend_reg_dev_count(reg) && ggml_backend_reg_dev_get(reg, dev_index) != dev) {
            dev_index++;
        }
        if (dev_index == ggml_backend_reg_dev_count(reg)) {
            throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
        }
        if (ggml_backend_buffer_type_t buft = split_buffer_type(dev_index, tensor_split)) {
            buft_list.emplace_back(dev, buft);
        }
    }

    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    add_extra_bufts(buft_list, dev);

    return buft_list;
}

struct llama_model::impl {
    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    llama_mmaps mappings;

    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input  = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
};

bool llama_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    const ggml_tensor * key = !res ? nullptr : w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;
    if (const auto it = prec_acc.find(key); it != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it->second);
    }
    if (const auto it = prec_src1.find(key); it != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it->second, 1);
    }
    return applied;
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string    key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int            kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != names.size()) {
        throw std::runtime_error(format("%s tensor/value length mismatch (%zu vs %zu)", key.c_str(), names.size(), n_values));
    }

    // the activations of a tensor whose value is false cannot be 4-bit
    const int8_t * a4 = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> no_a4;
    for (size_t i = 0; i < n_values; ++i) {
        if (a4[i] == 0) {
            no_a4.insert(names[i]);
        }
    }
    for (const auto & [name, w] : model.tensors_by_name) {
        if (no_a4.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    // params.tensor_split is borrowed, and the split of the KV cache of a meta device still reads it after load
    if (params.tensor_split != nullptr) {
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (no_alloc()) {
            // the one buffer is empty: what the tensors of the context would take is computed
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    // the first buffer type of the layer on whose device two activations can be added
    for (const auto & [dev, buft] : *pimpl->dev_layer.at(il).buft_list) {
        ggml_init_params ctx_params = { ggml_tensor_overhead()*8, nullptr, true };
        ggml_context_ptr ctx { ggml_init(ctx_params) };
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context");
        }

        ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
        ggml_tensor * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hparams.n_embd);
        ggml_tensor * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hparams.n_embd);
        a->buffer = b->buffer = buf.get();

        if (ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, b))) {
            return buft;
        }
    }

    throw std::runtime_error("no suitable buffer type found");
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    for (const auto & [tensor_name, tensor] : tensors_by_name) {
        if (tensor_name == name) {
            return tensor;
        }
    }
    return nullptr;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float llama_model::get_rope_freq_base(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const llama_layer & layer = layers[il];
    if (layer.rope_freqs != nullptr) {
        return layer.rope_freqs;
    }
    return cparams.n_ctx_seq > hparams.n_ctx_orig_yarn ? layer.rope_long : layer.rope_short;
}

void llama_model::print_info() const {
// one line "print_info: <key> = <value>", the keys padded to one width
#define INFO(key, value_fmt, ...) LLAMA_LOG_INFO("print_info: %-21s = " value_fmt "\n", key, __VA_ARGS__)

    // the value of every layer: a single number if the layers agree, else the list
    const auto per_layer = [&](const auto & get) {
        std::vector<int32_t> values;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            values.push_back(get(il));
        }
        if (values.empty()) {
            return std::string();
        }
        if (std::count(values.begin(), values.end(), values[0]) == (ptrdiff_t) values.size()) {
            return std::to_string(values[0]);
        }
        std::string res = "[";
        for (size_t i = 0; i < values.size(); ++i) {
            res += (i > 0 ? ", " : "") + std::to_string(values[i]);
        }
        return res + "]";
    };

    INFO("arch",       "%s", arch_name().c_str());
    INFO("vocab_only", "%d", hparams.vocab_only);
    INFO("no_alloc",   "%d", no_alloc());

    if (!hparams.vocab_only) {
        INFO("n_ctx_train",        "%u",   hparams.n_ctx_train);
        INFO("n_embd_inp",         "%u",   hparams.n_embd_inp());
        INFO("n_embd",             "%u",   hparams.n_embd);
        INFO("n_embd_out",         "%u",   hparams.n_embd_out());
        INFO("n_layer",            "%u",   hparams.n_layer());
        INFO("n_layer_all",        "%u",   hparams.n_layer_all);
        INFO("n_head",             "%s",   per_layer([&](uint32_t il) { return hparams.n_head(il);    }).c_str());
        INFO("n_head_kv",          "%s",   per_layer([&](uint32_t il) { return hparams.n_head_kv(il); }).c_str());
        INFO("n_rot",              "%u",   hparams.n_rot_full);
        INFO("n_swa",              "%u",   hparams.n_swa);
        INFO("is_swa_any",         "%u",   hparams.is_swa_any());
        INFO("non_causal_type",    "%d",   hparams.non_causal_type);
        INFO("n_embd_head_k",      "%u",   hparams.n_embd_head_k_full);
        INFO("n_embd_head_v",      "%u",   hparams.n_embd_head_v_full);
        INFO("n_gqa",              "%s",   per_layer([&](uint32_t il) { return hparams.n_gqa(il);        }).c_str());
        INFO("n_embd_k_gqa",       "%s",   per_layer([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }).c_str());
        INFO("n_embd_v_gqa",       "%s",   per_layer([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }).c_str());
        INFO("f_norm_eps",         "%.1e", hparams.f_norm_eps);
        INFO("f_norm_rms_eps",     "%.1e", hparams.f_norm_rms_eps);
        INFO("f_clamp_kqv",        "%.1e", hparams.f_clamp_kqv);
        INFO("f_max_alibi_bias",   "%.1e", hparams.f_max_alibi_bias);
        INFO("f_logit_scale",      "%.1e", hparams.f_logit_scale);
        INFO("f_attn_scale",       "%.1e", hparams.f_attention_scale);
        INFO("f_attn_value_scale", "%.4f", hparams.f_attn_value_scale);
        INFO("n_ff",               "%s",   per_layer([&](uint32_t il) { return hparams.n_ff(il); }).c_str());
        INFO("n_expert",           "%u",   hparams.n_expert);
        INFO("n_expert_used",      "%u",   hparams.n_expert_used());
        INFO("n_expert_groups",    "%d",   hparams.n_expert_groups);
        INFO("n_group_used",       "%d",   hparams.n_group_used);
        INFO("causal attn",        "%d",   hparams.causal_attn);
        INFO("pooling type",       "%d",   hparams.pooling_type);
        INFO("rope type",          "%d",   hparams.rope_type);
        INFO("rope scaling",       "%s",   llama_rope_scaling_type_name(hparams.rope_scaling_type_train).c_str());
        INFO("freq_base_train",    "%.1f", hparams.rope_freq_base_train);
        INFO("freq_scale_train",   "%g",   hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            INFO("freq_base_swa",     "%.1f", hparams.rope_freq_base_train_swa);
            INFO("freq_scale_swa",    "%g",   hparams.rope_freq_scale_train_swa);
            INFO("n_embd_head_k_swa", "%u",   hparams.n_embd_head_k_swa);
            INFO("n_embd_head_v_swa", "%u",   hparams.n_embd_head_v_swa);
            INFO("n_rot_swa",         "%u",   hparams.n_rot_swa);
        }
        INFO("n_ctx_orig_yarn",    "%u",   hparams.n_ctx_orig_yarn);
        INFO("rope_yarn_log_mul",  "%.4f", hparams.rope_yarn_log_mul);
        INFO("rope_finetuned",     "%s",   hparams.rope_finetuned ? "yes" : "unknown");

        const auto & deepstack = hparams.deepstack_mapping_arr;
        if (arch == LLM_ARCH_GRANITE && std::any_of(deepstack.begin(), deepstack.end(), [](int32_t x) { return x >= 0; })) {
            INFO("deepstack_mapping_arr", "%s", per_layer([&](uint32_t il) { return deepstack[il]; }).c_str());
        }
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            INFO("mrope sections", "[%d, %d, %d, %d]", s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            INFO("rope section order", "%s", llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            INFO("n_cls_out", "%u", hparams.n_cls_out);
            for (size_t i = 0; i < classifier_labels.size(); ++i) {
                INFO(format("cls_label[%2zu]", i).c_str(), "%s", classifier_labels[i].c_str());
            }
        }

        switch (arch) {
            case LLM_ARCH_MAMBA:
            case LLM_ARCH_MAMBA2:
            case LLM_ARCH_JAMBA:
            case LLM_ARCH_FALCON_H1:
            case LLM_ARCH_PLAMO2:
            case LLM_ARCH_GRANITE_HYBRID:
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_CLOVER_MOE:
            case LLM_ARCH_ZONOS3:
            case LLM_ARCH_NEMOTRON_H:
            case LLM_ARCH_NEMOTRON_H_MOE:
                INFO("ssm_d_conv",     "%u", hparams.ssm_d_conv);
                INFO("ssm_d_inner",    "%u", hparams.ssm_d_inner);
                INFO("ssm_d_state",    "%u", hparams.ssm_d_state);
                INFO("ssm_dt_rank",    "%u", hparams.ssm_dt_rank);
                INFO("ssm_n_group",    "%u", hparams.ssm_n_group);
                INFO("ssm_dt_b_c_rms", "%d", hparams.ssm_dt_b_c_rms);
                break;
            default:
                break;
        }

        INFO("model type", "%s", type_name().c_str());

        static const struct { double min; double scale; char unit; } units[] = {
            { 1e12, 1e-12, 'T' }, { 1e9, 1e-9, 'B' }, { 1e6, 1e-6, 'M' }, { 0, 1e-3, 'K' },
        };
        for (const auto & unit : units) {
            if (pimpl->n_elements >= unit.min) {
                INFO("model params", "%.2f %c", pimpl->n_elements*unit.scale, unit.unit);
                break;
            }
        }

        INFO("general.name", "%s", name.c_str());

        const auto dense_lead     = [&] { INFO("n_layer_dense_lead",   "%d",   hparams.n_layer_dense_lead); };
        const auto ff_exp         = [&] { INFO("n_ff_exp",             "%d",   hparams.n_ff_exp()); };
        const auto ff_shexp       = [&] { INFO("n_ff_shexp",           "%d",   hparams.n_ff_shexp); };
        const auto expert_shared  = [&] { INFO("n_expert_shared",      "%d",   hparams.n_expert_shared); };
        const auto weights_scale  = [&] { INFO("expert_weights_scale", "%.1f", hparams.expert_weights_scale); };
        const auto weights_norm   = [&] { INFO("expert_weights_norm",  "%d",   hparams.expert_weights_norm); };
        const auto gating_func    = [&] { INFO("expert_gating_func",   "%s",   llama_expert_gating_func_name(hparams.expert_gating_func)); };

        switch (arch) {
            case LLM_ARCH_DEEPSEEK:
                dense_lead();
                ff_exp();
                expert_shared();
                weights_scale();
                break;
            case LLM_ARCH_DEEPSEEK2:
            case LLM_ARCH_DEEPSEEK2OCR:
            case LLM_ARCH_DEEPSEEK32:
            case LLM_ARCH_GLM_DSA:
            case LLM_ARCH_DOTS3NOTE:
            case LLM_ARCH_MISTRAL4:
            case LLM_ARCH_MISTRAL_LARGE4:
            case LLM_ARCH_HY_V4:
            case LLM_ARCH_HY_V4_FLASH:
                dense_lead();
                INFO("n_lora_q",          "%d", hparams.n_lora_q);
                INFO("n_lora_kv",         "%d", hparams.n_lora_kv);
                INFO("n_embd_head_k_mla", "%d", hparams.n_embd_head_k_mla());
                INFO("n_embd_head_v_mla", "%d", hparams.n_embd_head_v_mla());
                ff_exp();
                expert_shared();
                weights_scale();
                weights_norm();
                gating_func();
                break;
            case LLM_ARCH_QWEN2MOE:
                ff_exp();
                ff_shexp();
                break;
            case LLM_ARCH_MELLUM:
            case LLM_ARCH_COHERE2MOE:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_OPENAI_MOE:
            case LLM_ARCH_QWEN3VLMOE:
            case LLM_ARCH_RND1:
                ff_exp();
                break;
            case LLM_ARCH_MINICPM:
            case LLM_ARCH_GRANITE:
            case LLM_ARCH_GRANITE_MOE:
            case LLM_ARCH_GRANITE_HYBRID:
            case LLM_ARCH_GRANITE_SWITCH:
            case LLM_ARCH_NEMOTRON_H_MOE:
                INFO("f_embedding_scale", "%f", hparams.f_embedding_scale);
                INFO("f_residual_scale",  "%f", hparams.f_residual_scale);
                INFO("f_attention_scale", "%f", hparams.f_attention_scale);
                ff_shexp();
                break;
            case LLM_ARCH_BAILINGMOE:
                dense_lead();
                ff_exp();
                expert_shared();
                weights_scale();
                weights_norm();
                break;
            case LLM_ARCH_BAILINGMOE2:
            case LLM_ARCH_BAILINGMOE3:
                dense_lead();
                ff_exp();
                ff_shexp();
                expert_shared();
                weights_scale();
                weights_norm();
                gating_func();
                INFO("n_layer_nextn", "%d", hparams.n_layer_nextn);
                break;
            case LLM_ARCH_SMALLTHINKER:
            case LLM_ARCH_LFM2MOE:
                ff_exp();
                gating_func();
                break;
            case LLM_ARCH_GROVEMOE:
                ff_exp();
                INFO("n_ff_chexp",         "%d",   hparams.n_ff_chexp);
                INFO("n_group_experts",    "%d",   hparams.n_group_experts);
                INFO("expert_group_scale", "%.2f", hparams.expert_group_scale);
                break;
            default:
                break;
        }
    }

    vocab.print_info();

#undef INFO
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // the non-causal decision graphs of LFM2 and LFM3 read the whole prompt in one batch
    if (arch == LLM_ARCH_LFM2 && !hparams.causal_attn && hparams.n_layer_decision > 0) {
        return nullptr;
    }
    if (arch == LLM_ARCH_LFM3 && !hparams.causal_attn) {
        return nullptr;
    }

    using filter_cb = llama_memory_i::layer_filter_cb;
    using reuse_cb  = llama_memory_i::layer_reuse_cb;
    using share_cb  = llama_kv_cache::layer_share_cb;

    const bool is_mtp    = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    const bool has_nextn = hparams.n_layer_nextn > 0;

    // layer filters: the trunk is what comes before the NextN layers, which only an MTP context attends
    const filter_cb trunk          = [this](uint32_t il) { return il <  hparams.n_layer(); };
    const filter_cb nextn          = [this](uint32_t il) { return il >= hparams.n_layer(); };
    const filter_cb trunk_attn     = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    const filter_cb trunk_recr     = [this](uint32_t il) { return il < hparams.n_layer() &&  hparams.is_recr(il); };
    const filter_cb trunk_attn_idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il); };
    const filter_cb trunk_idx      = [this](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };
    const filter_cb indexer_full   = [this](uint32_t il) { return hparams.is_indexer_full(il); };
    const filter_cb all            = [](uint32_t) { return true; };
    const filter_cb none           = [](uint32_t) { return false; };

    // a layer without KV of its own reads the cache of its source layer
    const reuse_cb reuse_kv_source = [this](int32_t il) -> int32_t {
        return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
    };

    const uint32_t rs_size = std::max((uint32_t) 1, cparams.n_seq_max);
    const bool     v_trans = !cparams.flash_attn;

    const auto kv = [&](llama_swa_type swa_type, const filter_cb & filter) {
        return new llama_kv_cache(*this, params.no_alloc, hparams, params.type_k, params.type_v, v_trans,
                cparams.offload_kqv, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max, hparams.n_swa, swa_type,
                nullptr, filter, nullptr, nullptr);
    };
    const auto kv_iswa = [&](llama_memory_t mem_other, const filter_cb & filter, const reuse_cb & reuse, const share_cb & share) {
        return new llama_kv_cache_iswa(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                cparams.offload_kqv, params.swa_full, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max,
                cparams.n_ubatch, mem_other, filter, reuse, share);
    };
    // filter_mla: layers with an MLA cache, filter_lid: layers with a cache of indexer keys
    const auto kv_dsa = [&](const filter_cb & filter_mla, const filter_cb & filter_lid, const reuse_cb & reuse) {
        return new llama_kv_cache_dsa(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                cparams.offload_kqv, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max, hparams.n_swa,
                hparams.swa_type, filter_mla, filter_lid, reuse);
    };
    const auto hybrid_idx = [&](filter_cb filter_attn, filter_cb filter_recr, filter_cb filter_idx) {
        return new llama_memory_hybrid_idx(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                cparams.n_ctx_seq, hparams.n_swa, hparams.swa_type, GGML_TYPE_F32, GGML_TYPE_F32, rs_size,
                cparams.n_seq_max, cparams.n_rs_seq, cparams.rs_replay, cparams.offload_kqv, cparams.kv_unified,
                std::move(filter_attn), std::move(filter_recr), std::move(filter_idx));
    };

    switch (arch) {
        // nothing is kept between batches
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_KOKORO:
        case LLM_ARCH_TINY_VOCA:
            return nullptr;

        case LLM_ARCH_MINIMAX_M3:
            // only the sparse (MSA) layers have a cache of indexer keys
            return new llama_kv_cache_msa(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                    cparams.offload_kqv, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max, hparams.n_swa,
                    hparams.swa_type, nullptr, trunk_idx, nullptr);

        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
            // the NextN head is dense MLA without indexer: the MTP context has a plain cache for its layers
            if (is_mtp && has_nextn) {
                return kv(hparams.swa_type, nextn);
            }
            return kv_dsa(has_nextn ? trunk : nullptr, arch == LLM_ARCH_GLM_DSA ? trunk_idx : trunk, nullptr);

        case LLM_ARCH_MISTRAL_LARGE4:
            return kv_dsa(nullptr, indexer_full, reuse_kv_source);

        case LLM_ARCH_GLM5_NEXT:
            // the KDA layers are recurrent, the DSA layers have a K-only MLA cache and a cache of indexer keys
            if (is_mtp) {
                if (!has_nextn) {
                    throw std::runtime_error("GLM5-Next MTP requires the NextN block, convert without --no-mtp");
                }
                return hybrid_idx(nextn, none, nextn);
            }
            return hybrid_idx(trunk_attn, trunk_recr, trunk_attn_idx);

        case LLM_ARCH_MOSHI:
            // all layers attend to one sliding window: a single cache masks it and reuses the cells that left it
            return kv(LLAMA_SWA_TYPE_STANDARD, nullptr);

        case LLM_ARCH_HY_V4:
            // a checkpoint without indexer has full attention
            if (hparams.indexer_top_k == 0) {
                return kv(hparams.swa_type, nullptr);
            }
            return kv_dsa(nullptr, indexer_full, nullptr);

        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_HY_V4_FLASH:
            GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);
            if (is_mtp && has_nextn) {
                return kv(hparams.swa_type, nextn);
            }
            // a DSA cache for the full attention layers of the trunk and a cache of the size of the window for SWA
            return new llama_kv_cache_dsa_iswa(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                    cparams.offload_kqv, params.swa_full, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max,
                    cparams.n_ubatch, has_nextn ? trunk : nullptr, trunk_idx, nullptr);

        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_DEEPSEEK4:
            GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);
            if (is_mtp) {
                return kv_iswa(nullptr, nextn, nullptr, nullptr);
            }
            return new llama_kv_cache_dsv4(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                    cparams.offload_kqv, params.swa_full, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max,
                    cparams.n_ubatch, cparams.n_rs_seq, nullptr, nullptr);

        case LLM_ARCH_DFLASH:
            // the DSV4 and ML4 DSpark stages keep one MLA-style K per position, the window is the draft ring
            if (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0) {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);
                return kv_iswa(nullptr, nullptr, nullptr, nullptr);
            }
            break;

        default:
            break;
    }

    if (llm_arch_is_recurrent(arch)) {
        return new llama_memory_recurrent(*this, params.no_alloc, GGML_TYPE_F32, GGML_TYPE_F32, cparams.offload_kqv,
                rs_size, cparams.n_seq_max, cparams.n_rs_seq, false, nullptr);
    }

    // the MTP head of these hybrid models is dense: its context has a plain KV cache
    const bool mtp_dense = is_mtp && (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
            arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_NEMOTRON_H_MOE);

    if (llm_arch_is_hybrid(arch) && !mtp_dense) {
        filter_cb filter_attn = nullptr;
        filter_cb filter_recr = nullptr;
        filter_cb filter_idx  = nullptr; // stays null if the file has no indexer tensors

        switch (arch) {
            case LLM_ARCH_KIMI_K31:
                filter_attn = trunk_attn;
                filter_recr = trunk_recr;
                filter_idx  = trunk_attn_idx;
                break;
            case LLM_ARCH_FALCON_H1:
            case LLM_ARCH_INKLING2:
            case LLM_ARCH_INKLING2_LOOP:
            case LLM_ARCH_ZAYA1:
                filter_attn = all;
                filter_recr = all;
                break;
            case LLM_ARCH_NEMOTRON_H:
            case LLM_ARCH_NEMOTRON_H_MOE:
                filter_attn = [this](uint32_t il) { return !hparams.is_recr(il) && hparams.n_ff(il) == 0; };
                filter_recr = [this](uint32_t il) { return  hparams.is_recr(il) && hparams.n_ff(il) == 0; };
                break;
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_CLOVER_MOE:
            case LLM_ARCH_QWEN4EXP:
            case LLM_ARCH_MINIMAX_01:
            case LLM_ARCH_ZONOS3:
                filter_attn = trunk_attn;
                filter_recr = trunk_recr;
                if (arch == LLM_ARCH_QWEN4EXP) {
                    // QSA runs on the dense attention layers
                    if (hparams.indexer_head_size > 0) {
                        filter_idx = trunk_attn;
                    }
                    // the MTP context holds the MTP block alone: its attention and indexer, no recurrent layer
                    if (is_mtp) {
                        filter_attn = nextn;
                        filter_recr = none;
                        if (filter_idx) {
                            filter_idx = nextn;
                        }
                    }
                }
                break;
            default:
                break;
        }

        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            return new llama_memory_hybrid_iswa(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                    params.swa_full, cparams.n_ctx_seq, cparams.n_ubatch, GGML_TYPE_F32, GGML_TYPE_F32, rs_size,
                    cparams.n_seq_max, cparams.n_rs_seq, cparams.offload_kqv, cparams.kv_unified,
                    std::move(filter_attn), std::move(filter_recr));
        }
        // sparse attention over a cache of indexer keys is a memory type of its own
        if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_KIMI_K31) {
            return hybrid_idx(std::move(filter_attn), std::move(filter_recr), std::move(filter_idx));
        }
        return new llama_memory_hybrid(*this, params.no_alloc, params.type_k, params.type_v, v_trans,
                cparams.n_ctx_seq, hparams.n_swa, hparams.swa_type, GGML_TYPE_F32, GGML_TYPE_F32, rs_size,
                cparams.n_seq_max, cparams.n_rs_seq, cparams.rs_replay, cparams.offload_kqv, cparams.kv_unified,
                std::move(filter_attn), std::move(filter_recr));
    }

    filter_cb filter = nullptr;
    if (mtp_dense) {
        filter = nextn;
    }
    // no filter if n_layer_nextn stands for a router layer that the trunk attends, or if the model has no trunk
    if (has_nextn && hparams.n_layer() > 0 && hparams.router_layer < 0) {
        filter = is_mtp ? nextn : trunk;
    }

    if (hparams.swa_type == LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(!hparams.is_swa_any());
        return kv(hparams.swa_type, filter);
    }

    GGML_ASSERT(hparams.is_swa_any());

    const reuse_cb reuse = arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4 ? reuse_kv_source : reuse_cb(nullptr);

    if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        // the layers share the last SWA layer and the last dense layer of the other context
        const share_cb share = [this, &cparams](int32_t il) {
            return llama_model_n_layer(llama_get_model(cparams.ctx_other)) - (hparams.is_swa(il) ? 2 : 1);
        };
        return kv_iswa(llama_get_memory(cparams.ctx_other), filter, reuse, share);
    }
    return kv_iswa(nullptr, filter, reuse, nullptr);
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    llm->build_logits();

    llm->build_sampling();

    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    llm->build_layer_inp_dev();
    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}

llama_model_base::llama_model_base(const llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY),
    TENSOR_NO_SCALE       (llama_model_loader::TENSOR_NO_SCALE) {}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes    = ml.n_bytes;
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    vocab.load(ml, LLM_KV(arch));
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // the metadata as text; of the arrays, only the string arrays whose key starts like this are kept
    static const std::string kept_array_prefix = "tokenizer.tts_dict";
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        const std::string key = gguf_get_key(ctx, i);
        if (gguf_get_kv_type(ctx, i) != GGUF_TYPE_ARRAY) {
            gguf_kv.emplace(key, gguf_kv_to_str(ctx, i));
        } else if (key.compare(0, kept_array_prefix.size(), kept_array_prefix) == 0 && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
            auto & arr = gguf_kv_arr[key];
            const size_t n = gguf_get_arr_n(ctx, i);
            arr.reserve(n);
            for (size_t j = 0; j < n; j++) {
                arr.emplace_back(gguf_get_arr_str(ctx, i, j));
            }
        }
    }

    load_hparams_hadamard(ml);

    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // a vocabulary needs no hparams, and a CLIP model has only tensors
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,           hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,         hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,     hparams.n_embd_out_impl,          false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,         hparams.causal_attn,              false);
    ml.get_key(LLM_KV_POOLING_TYPE,             hparams.pooling_type,             false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE,  hparams.pooling_type_cls,         false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);

    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        // the names of transformers, where "gelu" is the exact (erf) one
        static const std::map<std::string, ggml_unary_op> acts = {
            { "gelu", GGML_UNARY_OP_GELU_ERF },
            { "silu", GGML_UNARY_OP_SILU     },
            { "tanh", GGML_UNARY_OP_TANH     },
        };
        const auto it = acts.find(act_cls);
        GGML_ASSERT(it != acts.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }

    ml.get_key(LLM_KV_BLOCK_COUNT, hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);

    const uint32_t n_layer_all = hparams.n_layer_all;

    ml.get_key(LLM_KV_EXPERT_COUNT, hparams.n_expert, false);
    hparams.n_expert_used_arr.fill(0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if ((arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) && hparams.n_expert <= 1) {
        hparams.n_expert = 0;
        hparams.n_expert_used_arr.fill(0);
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= n_layer_all);
    }

    // the layers of a model can route to different numbers of experts: the largest one is checked
    const uint32_t n_expert_used_max = hparams.n_expert_used_max();

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(n_expert_used_max <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(n_expert_used_max > 0);
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(n_expert_used_max == 0);
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    hparams.n_ff_exp_arr.fill(0);
    hparams.rope_sections.fill(0);
    hparams.rope_pattern.fill(1);
    hparams.is_swa_impl.fill(0);
    hparams.is_recr_impl.fill(llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    hparams.is_indexer_full_impl.fill(0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    hparams.xielu_alpha_n.fill(0.0f);
    hparams.xielu_alpha_p.fill(0.0f);
    hparams.xielu_beta.fill(0.0f);
    hparams.xielu_eps.fill(0.0f);

    hparams.swiglu_clamp_exp.fill(0.0f);
    hparams.swiglu_clamp_shexp.fill(0.0f);
    hparams.swiglu_clamp.fill(0.0f);

    hparams.deepstack_mapping_arr.fill(-1);

    hparams.n_ff_arr.fill(0);
    hparams.n_head_arr.fill(0);
    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, n_layer_all, false);

    // without a KV head count, a layer has as many KV heads as heads
    hparams.n_head_kv_arr = hparams.n_head_arr;
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = enum_from_name(LLAMA_ROPE_SCALING_TYPES, rope_scaling, LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = enum_from_name(LLAMA_ROPE_SECTION_ORDERS, rope_section_order, LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // the metadata has the inverse of the frequency scale, under a new or an old key
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);

    // head sizes and the rotated dims of a head; a model without attention heads has none
    hparams.n_embd_head_k_full = 0;
    hparams.n_embd_head_v_full = 0;
    hparams.n_rot_full         = 0;
    if (hparams.n_head() > 0) {
        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        hparams.n_rot_full = hparams.n_embd_head_k_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        const bool rotates_whole_head = arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED;
        if (rotates_whole_head && hparams.n_rot_full != hparams.n_embd_head_k_full) {
            throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
        }
    }

    // the SWA layers have the sizes of the others unless the metadata says otherwise
    hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
    hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
    hparams.n_rot_swa         = hparams.n_rot_full;
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   hparams.n_embd_head_k_swa, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);
    ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA,   hparams.n_rot_swa,         false);

    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);

    load_arch_hparams(ml);

    pimpl->n_bytes  = ml.n_bytes;
    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();
    pimpl->ftype    = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_prec_policy(llama_model_loader & ml) {
    // the router is computed in F32, as the reference implementation of DeepSeek-V4 does
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    if (getenv("LLAMA_MOE_AMAX_SKIP") != nullptr) {
        LLAMA_LOG_WARN("LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled\n");

        if (llm_arch_mmid_down_bf16(arch)) {
            for (const auto & layer : layers) {
                prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
            }
        }
    }

    prec_policy.load(ml, *this);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const bool use_mlock    = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const int  n_layer_all  = hparams.n_layer_all;
    const int  n_gpu_layers = this->n_gpu_layers();

    llama_mlocks * mlock_mmaps = use_mlock ? &pimpl->mlock_mmaps : nullptr;

    this->ml = &ml; // for create_tensor() without a loader

    // what is left to choose is turned off by a device that cannot use a mapped file (iGPUs): mmap with
    // LLAMA_LOAD_MODE_AUTO, and lazy reading with LLAMA_LAZY_MODE_AUTO when the file is not mapped
    const auto all_devices_mmap = [&] {
        return std::all_of(devices.begin(), devices.end(), [](const llama_device & dev) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            return props.caps.mmap_support;
        });
    };
    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO && !all_devices_mmap()) {
        ml.use_mmap = false;
    }
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap && !all_devices_mmap()) {
        ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
    }

    const llama_load_mode load_mode = params.load_mode != LLAMA_LOAD_MODE_AUTO ? params.load_mode
        : ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n", __func__, llama_load_mode_name(load_mode));

    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, params.split_mode, params.tensor_split);
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = cpu_device(__func__);

    // the part of the offloaded layers that each device takes, as running sums that end at 1: by tensor_split, or
    // else by free memory
    const size_t  n_dev        = n_devices();
    const float * tensor_split = params.tensor_split;
    const bool    by_memory    = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_dev, [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_dev);
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_dev; ++i) {
        float split = 0.0f;
        if (by_memory) {
            size_t total;
            size_t free;
            ggml_backend_dev_memory(devices[i].dev, &free, &total);
            // a device that reports no memory at all is taken to use the memory of the host
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            split = free;
        } else {
            split = tensor_split[i];
        }
        split_sum += split;
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_dev; ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_dev;
    }

    // the last n_gpu_layers of the layers and the output go to the devices
    const int i_gpu_start    = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    const auto get_layer_dev = [&](int il) -> impl::layer_dev {
        impl::layer_dev res = { cpu_dev, &pimpl->cpu_buft_list };
        if (il >= i_gpu_start && il - i_gpu_start < act_gpu_layers) {
            const int i_dev = std::upper_bound(splits.begin(), splits.end(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
            res.dev       = devices.at(i_dev).dev;
            res.buft_list = &pimpl->gpu_buft_list.at(res.dev);
        }
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n",
                il, ggml_backend_dev_name(res.dev), il < n_layer_all && hparams.is_swa(il));
        return res;
    };

    // offloading the input layer gains very little: it stays on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_dev(il);
    }
    pimpl->dev_output = get_layer_dev(n_layer_all);

    if (hparams.n_expert > 0 && hparams.n_expert_used_max() == 0) {
        throw std::runtime_error("model has expert layers but no expert layers are used");
    }

    layers.resize(n_layer_all);

    load_arch_tensors(ml);

    const LLM_TN tn(arch); // the member was made before the arch was set
    for (int il = 0; il < n_layer_all; ++il) {
        if (!hparams.has_kv(il)) {
            continue;
        }
        auto & layer = layers[il];
        layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", il), {1}, TENSOR_NOT_REQUIRED);
        layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", il), {1}, TENSOR_NOT_REQUIRED);

        for (const ggml_tensor * scale : { layer.k_cache_s, layer.v_cache_s }) {
            if (scale && scale->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("KV cache scales for layer %d must be F32", il));
            }
        }
    }
    post_arch_tensors(ml);

    ml.done_getting_tensors();

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    load_prec_policy(ml);

    ml.init_mappings(true, mlock_mmaps);
    pimpl->mappings.reserve(ml.mappings.size());

    // the contexts with their buffers in the order of loading; pimpl->ctxs_bufs owns them
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // a context has one buffer per file, or more if its tensors lie in separate ranges of a file
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_context * ctx = ctx_ptr.get();
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        const ggml_backend_buffer_type_t buft = ctx_key.buft;

        // the buffer type of the CPU backend has no device
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            dev = cpu_dev;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, except in the memory fit pass, which maps nothing
        const bool is_mapped = ml.use_mmap || (ctx_key.lazy && !ml.no_alloc);

        if (is_mapped && props.caps.buffer_from_host_ptr && buft == ggml_backend_dev_buffer_type(dev)) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // only the ranges that hold tensors of this context are wrapped: a buffer pins what it wraps
                // (Metal on Apple silicon), and the tensors of the other contexts (lazy tensors, MoE tensors kept on
                // the CPU) have to stay out of RAM. A model larger than the largest Metal buffer can also be
                // offloaded in part this way.
                char * addr = (char *) ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                // an empty buffer for the weights to point at, so that the scheduler does not allocate them
                buf = ggml_backend_buft_alloc_buffer(buft, 0);
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf;
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // the buffers of the tensors are locked: a multi buffer has no base, and its parts are pageable memory
            // when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> locked;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer == nullptr || std::find(locked.begin(), locked.end(), t->buffer) != locked.end()) {
                        continue;
                    }
                    locked.push_back(t->buffer);
                }
                for (ggml_backend_buffer_t lock_buf : locked) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    pimpl->mlock_bufs.back()->init   (ggml_backend_buffer_get_base(lock_buf));
                    pimpl->mlock_bufs.back()->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        for (auto & buf : bufs) {
            // the scheduler prefers to run an op on the backend that has its weights
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            buf_ptrs.push_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));
        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);
        if (n_gpu > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, std::max(n_gpu - 1, 0));
        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, n_layer_all + 1), n_layer_all + 1);
    }

    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf : bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc) {
        return true;
    }

    // without mmap, the tensors of a buffer that is not on the host pass through a staging buffer: they are loaded
    // first, while the fewest weights are in memory
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            return !x.second.empty() && !ggml_backend_buffer_is_host(x.second[0]);
        });
    }

    for (auto & [ctx, bufs] : ctx_bufs) {
        if (!ml.load_all_data(ctx, bufs, mlock_mmaps, params.progress_callback, params.progress_callback_user_data)) {
            return false;
        }
    }

    for (auto & mapping : ml.mappings) {
        pimpl->mappings.emplace_back(std::move(mapping));
    }

    if (per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    load_tensors_hadamard();

    return true;
}

// Reads and checks the prism.hadamard metadata. A folded weight W_f = W*D*H has the +1/-1 signs D and the normalized
// block Hadamard matrix H folded in; as H*H = I and D*D = I, W*x = W_f*(H*(D*x)): the graph applies D, then H, to
// the input of the matmul.
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    static const char * const token_embd = "token_embd.weight";

    uint32_t version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, version, false)) {
        if (version != 1 && version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", version));
        }

        // the rotation blocks of the inputs of ffn_down, attn_output and ssm_out would lie across the slices of the
        // devices, and the sign vectors and the grouped head order of ssm_out have no split state
        if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("LLAMA_SPLIT_MODE_TENSOR is not supported for models with Hadamard-folded weights (prism.hadamard), use -sm layer");
        }

        if ((version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t    block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE,   block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM,    transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS,         axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE,    sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            // sign_values holds the vectors of all widths, one after the other
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // an empty sign table would act as identity and change the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & signs = hdmd.sign_data[width];
                signs.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                if (std::any_of(signs.begin(), signs.end(), [](int32_t v) { return v != 1 && v != -1; })) {
                    throw std::runtime_error("prism.hadamard sign values must be +/-1");
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm and build_lora_mm_id apply the transform: architectures and tensors whose matmuls may
        // not go through them are refused
        switch (arch) {
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // the output head is built with build_lora_mm in every architecture
        static const std::regex foldable(
            "output\\.weight|blk\\.\\d+\\.("
            "attn_q|attn_k|attn_v|attn_qkv|attn_gate|attn_output|"
            "ffn_gate|ffn_up|ffn_down|"
            "ffn_gate_exps|ffn_up_exps|ffn_down_exps|ffn_gate_up_exps|"
            "ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp|"
            "ssm_out)\\.weight");

        for (const auto & weight_name : weight_names) {
            if (!std::regex_match(weight_name, foldable)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // a table that is read by row lookup holds latent rows: the inverse transform is applied to the rows read,
        // which the graph does for the token embedding only
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & inverse_name : inverse_names) {
            if (inverse_name != token_embd) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", inverse_name.c_str()));
            }
            if (hdmd.weight_blocks.count(inverse_name) || !hdmd.inverse_blocks.emplace(inverse_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", inverse_name.c_str()));
            }
        }
    }

    const auto latent_embd = hdmd.inverse_blocks.find(token_embd);
    if (hdmd.tied_output) {
        if (version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        if (latent_embd == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace(token_embd, latent_embd->second);
    } else if (latent_embd != hdmd.inverse_blocks.end() && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// Makes what the file does not hold: a Hadamard matrix per block size and a sign vector per width, on the buffer type
// of the weights that use them, and with them the transforms of hdmd.rot and hdmd.inv.
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    const auto new_tensor = [&](const char * what, const std::string & name, ggml_backend_buffer_type_t buft,
                                int n_dims, int64_t n, const std::vector<float> & data) {
        ggml_init_params ctx_params = { ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ctx_params) };
        if (!ctx) {
            throw std::runtime_error(format("failed to create Hadamard %s context", what));
        }

        const int64_t ne[2] = { n, n };
        ggml_tensor * tensor = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(tensor, name.c_str());

        ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
        if (!buffer) {
            throw std::runtime_error(format("unable to allocate %s Hadamard %s buffer", ggml_backend_buft_name(buft), what));
        }
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(float));

        std::vector<ggml_backend_buffer_ptr> buffers;
        buffers.emplace_back(std::move(buffer));
        pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
        return tensor;
    };

    using tensor_key = std::pair<uint32_t, ggml_backend_buffer_type_t>; // block size or width, buffer type
    std::map<tensor_key, ggml_tensor *> rotations;
    std::map<tensor_key, ggml_tensor *> sign_tensors;

    // the inverse transforms are on the buffer type of the forward rotations, not on the host type of a table that
    // is mapped on the CPU, which would cost a round trip to the device per token
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const bool is_inverse : { false, true }) {
        for (const auto & [weight_name, block_size] : is_inverse ? hdmd.inverse_blocks : hdmd.weight_blocks) {
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = is_inverse ? tok_embd : output;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // an extra buffer type of the CPU (CPU_REPACK) only takes tensors that it can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft); dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                buft = ggml_backend_dev_buffer_type(dev);
            }
            if (!is_inverse) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }

            ggml_tensor *& rotation = rotations[{ block_size, buft }];
            if (rotation == nullptr) {
                // the normalized Sylvester matrix: the sign of an entry is the parity of the bits that row and
                // column share
                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        data[(size_t) row * block_size + col] = std::bitset<32>(row & col).count() % 2 ? -scale : scale;
                    }
                }
                rotation = new_tensor("rotation", format("prism.hadamard.%u", block_size), buft, 2, block_size, data);
            }

            ggml_tensor * signs = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                ggml_tensor *& sign_tensor = sign_tensors[{ width, buft }];
                if (sign_tensor == nullptr) {
                    sign_tensor = new_tensor("sign", format("prism.hadamard.signs.%u", width), buft, 1, width,
                            std::vector<float>(sd->second.begin(), sd->second.end()));
                }
                signs = sign_tensor;
            }

            llama_hadamard_transform transform { rotation, signs };
            // the output projection of a GDN reads its value heads in tiled order, see set_gdn_v_perm()
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos &&
                !transform.set_gdn_v_perm(weight->ne[0], hparams.ssm_dt_rank, hparams.ssm_n_group)) {
                throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
            }
            (is_inverse ? hdmd.inv : hdmd.rot).emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // a block that is no layer of the model (a block of a head) goes with the output
    const buft_list_t * buft_list_layer = tn.bid == -1 ? nullptr
        : (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer[tn.bid].buft_list : pimpl->dev_output.buft_list;

    const auto create = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & shape, int f) {
        return ml.create_tensor(hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list,
                buft_list_layer, name, shape, f);
    };

    ggml_tensor * t = create(tn, ne, flags);

    // the weight of a matmul can have scales in the file; they are also asked for when a skipped weight gives none
    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if ((op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) || (t == nullptr && !(flags & TENSOR_SKIP))) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    for (const bool is_input : { false, true }) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, is_input ? "input_scale" : "scale", tn.bid, tn.xid);
        const std::string name = tn_s.str();

        // a scale has the shape that the file gives it
        const int64_t * ne_s = nullptr;
        if (const ggml_tensor * meta = ml.get_tensor_meta(name.c_str())) {
            ne_s = meta->ne;
        } else if (const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str()); tid != -1) {
            ne_s = gguf_get_tensor_ne(ml.metadata, tid);
        } else {
            continue;
        }

        ggml_tensor * s = create(tn_s, {ne_s[0], ne_s[1], ne_s[2], ne_s[3]}, scale_flags);
        if (t == nullptr || s == nullptr) {
            continue;
        }
        if (s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("scale tensor %s must be F32", s->name));
        }
        if (is_input && !ggml_is_scalar(s) && !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
            throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
        }
        (is_input ? w_scales.input_scale : w_scales.scale)[t] = s;
    }

    return t;
}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    const auto create = [&](llm_tensor tensor, int64_t n_out, int f) {
        return create_tensor(tn(tensor, "weight", bid), {n_embd_, n_out, n_expert_}, f);
    };

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create(LLM_TENSOR_FFN_GATE_UP_EXPS, n_ff_ * 2, skip | TENSOR_SKIP_IF_VIRTUAL);
        create(LLM_TENSOR_FFN_GATE_EXPS,    n_ff_,     skip);
        create(LLM_TENSOR_FFN_UP_EXPS,      n_ff_,     skip);
        return;
    }

    layer.ffn_gate_up_exps = create(LLM_TENSOR_FFN_GATE_UP_EXPS, n_ff_ * 2, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create(LLM_TENSOR_FFN_GATE_EXPS, n_ff_, flags);
        layer.ffn_up_exps   = create(LLM_TENSOR_FFN_UP_EXPS,   n_ff_, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_, int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    const auto weight = [&](llm_tensor tensor, int64_t n_out, int f) {
        return create_tensor(tn(tensor, "weight", bid), {n_embd_, n_out}, f);
    };
    const auto bias = [&](llm_tensor tensor, int64_t n_out, int f) {
        return create_tensor(tn(tensor, "bias", bid), {n_out}, f);
    };

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        weight(LLM_TENSOR_ATTN_QKV, n_embd_qkv, skip | TENSOR_SKIP_IF_VIRTUAL);
        bias  (LLM_TENSOR_ATTN_QKV, n_embd_qkv, skip | TENSOR_SKIP_IF_VIRTUAL);
        weight(LLM_TENSOR_ATTN_Q,   n_embd_q_,  skip);
        weight(LLM_TENSOR_ATTN_K,   n_embd_k_,  skip);
        weight(LLM_TENSOR_ATTN_V,   n_embd_v_,  skip);
        bias  (LLM_TENSOR_ATTN_Q,   n_embd_q_,  skip);
        bias  (LLM_TENSOR_ATTN_K,   n_embd_k_,  skip);
        bias  (LLM_TENSOR_ATTN_V,   n_embd_v_,  skip);
        return;
    }

    layer.wqkv = weight(LLM_TENSOR_ATTN_QKV, n_embd_qkv, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = bias(LLM_TENSOR_ATTN_QKV, n_embd_qkv, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (layer.wqkv_b) {
            return;
        }
        // old and custom files can have separate Q, K and V biases beside the fused weight
    } else {
        layer.wq = weight(LLM_TENSOR_ATTN_Q, n_embd_q_, flags);
        layer.wk = weight(LLM_TENSOR_ATTN_K, n_embd_k_, flags);
        layer.wv = weight(LLM_TENSOR_ATTN_V, n_embd_v_, flags);
    }
    layer.wq_b = bias(LLM_TENSOR_ATTN_Q, n_embd_q_, TENSOR_NOT_REQUIRED);
    layer.wk_b = bias(LLM_TENSOR_ATTN_K, n_embd_k_, TENSOR_NOT_REQUIRED);
    layer.wv_b = bias(LLM_TENSOR_ATTN_V, n_embd_v_, TENSOR_NOT_REQUIRED);
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    nextn_flags_t res = { 0, 0 };

    // a file without the first layer of the trunk holds only the NextN layers, and the other way round
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            res.trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            res.mtp = TENSOR_NOT_REQUIRED;
        }
    }
    if (!ml.load_mtp) {
        res.mtp |= TENSOR_SKIP;
    }

    return res;
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

llama_model_params llama_model_default_params() {
    llama_model_params result = {};

    result.n_gpu_layers    = -1;
    result.split_mode      = LLAMA_SPLIT_MODE_LAYER;
    result.load_mode       = LLAMA_LOAD_MODE_AUTO;
    result.lazy_mode       = LLAMA_LAZY_MODE_AUTO;
    result.use_extra_bufts = true;

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // the window of the dsv4 cache cannot serve a rollback, as the cache also holds other compression ratios
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

llama_dflash_variant llama_model_dflash_variant(const llama_model * model) {
    const auto * dflash = dynamic_cast<const llama_model_dflash *>(model);
    if (dflash != nullptr) {
        switch (dflash->variant) {
            case llama_model_dflash::VARIANT_DFLASH:   return LLAMA_DFLASH_VARIANT_DFLASH;
            case llama_model_dflash::VARIANT_DFLASH2:  return LLAMA_DFLASH_VARIANT_DFLASH2;
            case llama_model_dflash::VARIANT_DSPARK:   return LLAMA_DFLASH_VARIANT_DSPARK;
            case llama_model_dflash::VARIANT_LILICORR: return LLAMA_DFLASH_VARIANT_LILICORR;
        }
    }
    return LLAMA_DFLASH_VARIANT_NONE;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    return model->target_layer_ids.empty() ? nullptr : model->target_layer_ids.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

static const char * label_at(const std::vector<std::string> & labels, uint32_t i) {
    return i < labels.size() ? labels[i].c_str() : nullptr;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    return label_at(model->classifier_labels, i);
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    return label_at(model->decision_labels, i);
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    const llama_hparams & hparams = model->hparams;

    switch (model->arch) {
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");

        // files of these for vision and language have mrope sections
        case LLM_ARCH_GLM4:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_HUNYUAN_VL:
            if (hparams.use_mrope()) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            break;
        // the rope rows stay interleaved and the graph reorders them for M-RoPE (src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            if (hparams.use_mrope()) {
                return LLAMA_ROPE_TYPE_IMROPE;
            }
            break;
        case LLM_ARCH_DFLASH:
            // a draft for an M-RoPE target has rope sections and follows the temporal dim of the target
            if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // the DSV4 and ML4 DSpark drafters, unlike the older DFlash backbones
            if (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0) {
                return LLAMA_ROPE_TYPE_NORM;
            }
            break;
        default:
            break;
    }

    switch (model->arch) {
#define LLM_MODEL_ROPE(id, cls, rope) case LLM_ARCH_##id: return LLAMA_ROPE_TYPE_##rope;
        LLM_MODELS(LLM_MODEL_ROPE)
#undef LLM_MODEL_ROPE
        default:
            return LLAMA_ROPE_TYPE_NONE;
    }
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

static int32_t meta_str(const std::string * str, char * buf, size_t buf_size) {
    if (str == nullptr) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", str->c_str());
}

static const std::pair<const std::string, std::string> * meta_at(const llama_model * model, int32_t i) {
    if (i < 0 || i >= (int) model->gguf_kv.size()) {
        return nullptr;
    }
    return &*std::next(model->gguf_kv.begin(), i);
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto it = model->gguf_kv.find(key);
    return meta_str(it == model->gguf_kv.end() ? nullptr : &it->second, buf, buf_size);
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int) model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    const auto * kv = meta_at(model, i);
    return meta_str(kv ? &kv->first : nullptr, buf, buf_size);
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    const auto * kv = meta_at(model, i);
    return meta_str(kv ? &kv->second : nullptr, buf, buf_size);
}

int32_t llama_model_meta_arr_n(const llama_model * model, const char * key) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || it->second.size() > (size_t) INT32_MAX) {
        return -1;
    }
    return (int32_t) it->second.size();
}

const char * llama_model_meta_arr_str(const llama_model * model, const char * key, int32_t i) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || i < 0 || (size_t) i >= it->second.size()) {
        return nullptr;
    }
    return it->second[i].c_str();
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto it = model->gguf_kv.find(LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE));
    if (it != model->gguf_kv.end()) {
        return it->second.c_str();
    }

    // Mistral-Small-2503 has no chat template in its file; a one-off for a very popular model, not a list to extend
    if (!name && model->vocab.get_pre_type() == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
        return "mistral-v7-tekken";
    }
    return nullptr;
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:
            return true;
        default:
            return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    return model->arch != LLM_ARCH_T5ENCODER;
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t) model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int) model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

// rows [row0, row0 + n_rows) of a 2D tensor as F32
static void tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t nelements = (size_t) n_rows * tensor->ne[0];
    const size_t offset    = (size_t) row0 * tensor->nb[1];
    const size_t nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    const ggml_tensor * tensor = model->tok_embd;
    if (model->vocab.n_tokens() == 0 || tensor == nullptr) {
        return 0;
    }

    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // the return type
    if (out != nullptr) {
        tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);
    }
    return (uint32_t) nelements;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    const ggml_tensor * tensor = model->tok_embd;
    if (model->vocab.n_tokens() == 0 || tensor == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }
    return n_tokens * (uint32_t) tensor->ne[0];
}
