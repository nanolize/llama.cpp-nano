#include "llama-model-saver.h"

#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

void put(gguf_context * ctx, const char * key, bool value)     { gguf_set_val_bool(ctx, key, value); }
void put(gguf_context * ctx, const char * key, float value)    { gguf_set_val_f32(ctx, key, value); }
void put(gguf_context * ctx, const char * key, uint32_t value) { gguf_set_val_u32(ctx, key, value); }
void put(gguf_context * ctx, const char * key, int32_t value)  { gguf_set_val_i32(ctx, key, value); }

// an empty string is not written
void put(gguf_context * ctx, const char * key, const std::string & value) {
    if (!value.empty()) {
        gguf_set_val_str(ctx, key, value.c_str());
    }
}

// written also when empty
void put(gguf_context * ctx, const char * key, const std::vector<std::string> & value) {
    std::vector<const char *> strs;
    for (const auto & s : value) {
        strs.push_back(s.c_str());
    }
    gguf_set_arr_str(ctx, key, strs.data(), strs.size());
}

// A std::array or std::vector of numbers. An empty one is not written; aborts for an element type that
// has no GGUF array type here, such as the chars of a precompiled charsmap.
template <typename C, typename T = typename C::value_type>
void put(gguf_context * ctx, const char * key, const C & value) {
    if (value.empty()) {
        return;
    }
    const gguf_type type =
        std::is_same_v<T, uint32_t> ? GGUF_TYPE_UINT32  :
        std::is_same_v<T, int32_t>  ? GGUF_TYPE_INT32   :
        std::is_same_v<T, uint64_t> ? GGUF_TYPE_UINT64  :
        std::is_same_v<T, float>    ? GGUF_TYPE_FLOAT32 : GGUF_TYPE_COUNT;
    if (type == GGUF_TYPE_COUNT) {
        GGML_ABORT("fatal error");
    }
    gguf_set_arr_data(ctx, key, type, value.data(), value.size());
}

// the first n values, converted to T
template <typename T, typename C>
std::vector<T> head(const C & values, size_t n) {
    return std::vector<T>(values.begin(), values.begin() + n);
}

// the file format has token types, the vocabulary has attributes: one that is no single type becomes undefined
int32_t token_type_of(llama_token_attr attr) {
    switch (attr) {
        case LLAMA_TOKEN_ATTR_UNKNOWN:      return LLAMA_TOKEN_TYPE_UNKNOWN;
        case LLAMA_TOKEN_ATTR_UNUSED:       return LLAMA_TOKEN_TYPE_UNUSED;
        case LLAMA_TOKEN_ATTR_NORMAL:       return LLAMA_TOKEN_TYPE_NORMAL;
        case LLAMA_TOKEN_ATTR_CONTROL:      return LLAMA_TOKEN_TYPE_CONTROL;
        case LLAMA_TOKEN_ATTR_USER_DEFINED: return LLAMA_TOKEN_TYPE_USER_DEFINED;
        case LLAMA_TOKEN_ATTR_BYTE:         return LLAMA_TOKEN_TYPE_BYTE;
        default:                            return LLAMA_TOKEN_TYPE_UNDEFINED;
    }
}

} // namespace

llama_model_saver::llama_model_saver(const struct llama_model * model) :
        gguf_ctx(gguf_init_empty()), model(model), llm_kv(model->arch) {
    GGML_ASSERT(llama_arch_supports_save(model->arch));
}

llama_model_saver::~llama_model_saver() {
    gguf_free(gguf_ctx);
}

void llama_model_saver::add_tensor(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return;
    }
    if (gguf_find_tensor(gguf_ctx, tensor->name) < 0) {
        gguf_add_tensor(gguf_ctx, tensor);
        return;
    }
    const std::string tensor_name = tensor->name;
    GGML_ASSERT(tensor_name == "rope_freqs.weight" || tensor_name == "rope_factors_long.weight" || tensor_name == "rope_factors_short.weight");
}

void llama_model_saver::add_kv_from_model() {
    const llama_model   & m     = *model;
    const llama_hparams & h     = m.hparams;
    const llama_vocab   & vocab = m.vocab;

    const auto kv = [&](enum llm_kv key, const auto & value) {
        put(gguf_ctx, llm_kv(key).c_str(), value);
    };

    // one value when all layers agree, else one per layer; the nextn layers are left out
    const auto kv_per_layer = [&](enum llm_kv key, const auto & values) {
        const size_t n = h.n_layer();
        GGML_ASSERT(n <= values.size());
        if (n == 0) {
            return;
        }
        const auto first = values.begin();
        if (std::equal(first + 1, first + n, first)) {
            kv(key, values[0]);
        } else {
            kv(key, std::vector(first, first + n));
        }
    };

    // llama_token is signed, the token ids of a file are unsigned
    const auto kv_token = [&](enum llm_kv key, llama_token id) {
        if (id != LLAMA_TOKEN_NULL) {
            kv(key, uint32_t(id));
        }
    };

    const uint32_t n_vocab = vocab.n_tokens();
    std::vector<std::string> tokens(n_vocab);
    std::vector<float>       scores(n_vocab);
    std::vector<int32_t>     token_types(n_vocab);
    if (vocab.get_type() != LLAMA_VOCAB_TYPE_NONE) {
        for (uint32_t id = 0; id < n_vocab; id++) {
            const auto & data = vocab.get_token_data(id);
            tokens[id]      = data.text;
            scores[id]      = data.score;
            token_types[id] = token_type_of(data.attr);
        }
    }

    kv(LLM_KV_GENERAL_ARCHITECTURE, m.arch_name());
    kv(LLM_KV_GENERAL_NAME,         m.name);

    kv(LLM_KV_VOCAB_SIZE, h.n_vocab_padded ? h.n_vocab_padded : n_vocab);
    if (h.n_vocab_unpadded > 0) {
        kv(LLM_KV_VOCAB_SIZE_UNPADDED, h.n_vocab_unpadded);
    }
    kv(LLM_KV_CONTEXT_LENGTH,   h.n_ctx_train);
    kv(LLM_KV_EMBEDDING_LENGTH, h.n_embd);
    if (h.n_embd_out_impl > 0) {
        kv(LLM_KV_EMBEDDING_LENGTH_OUT, h.n_embd_out_impl);
    }
    if (h.n_embd_per_layer > 0) {
        kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, h.n_embd_per_layer);
    }
    kv(LLM_KV_BLOCK_COUNT,               h.n_layer_all);
    kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, h.n_layer_dense_lead);
    kv_per_layer(LLM_KV_FEED_FORWARD_LENGTH,        h.n_ff_arr);
    kv_per_layer(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, h.n_ff_exp_arr);
    kv(LLM_KV_EXPERT_LATENT_LENGTH,              h.n_expert_latent);
    kv(LLM_KV_MOE_LATENT_SIZE,                   h.moe_latent_size);
    kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, h.n_ff_shexp);
    kv(LLM_KV_EXPERT_CHUNK_FEED_FORWARD_LENGTH,  h.n_ff_chexp);
    kv(LLM_KV_SWIGLU_CLAMP,       head<float>(h.swiglu_clamp,       h.n_layer_all));
    kv(LLM_KV_SWIGLU_CLAMP_EXP,   head<float>(h.swiglu_clamp_exp,   h.n_layer_all));
    kv(LLM_KV_SWIGLU_CLAMP_SHEXP, head<float>(h.swiglu_clamp_shexp, h.n_layer_all));
    kv(LLM_KV_USE_PARALLEL_RESIDUAL,   h.use_par_res);
    kv(LLM_KV_EXPERT_COUNT,            h.n_expert);
    kv(LLM_KV_EXPERT_USED_COUNT,       h.n_expert_used());
    kv(LLM_KV_EXPERT_SHARED_COUNT,     h.n_expert_shared);
    kv(LLM_KV_EXPERT_GROUP_COUNT,      h.n_expert_groups);
    kv(LLM_KV_EXPERT_GROUP_USED_COUNT, h.n_group_used);
    kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    h.expert_weights_scale);
    kv(LLM_KV_EXPERT_WEIGHTS_NORM,     h.expert_weights_norm);
    kv(LLM_KV_EXPERT_GATING_FUNC,      h.expert_gating_func);
    kv(LLM_KV_EXPERT_GROUP_SCALE,      h.expert_group_scale);
    kv(LLM_KV_EXPERTS_PER_GROUP,       h.n_group_experts);
    kv(LLM_KV_MOE_EVERY_N_LAYERS,      h.moe_every_n_layers);
    kv(LLM_KV_NEXTN_PREDICT_LAYERS,    h.n_layer_nextn);
    kv(LLM_KV_NUM_DEEPSTACK_LAYERS,    h.n_deepstack_layers);
    kv(LLM_KV_DEEPSTACK_MAPPING,       h.deepstack_mapping_arr);
    kv(LLM_KV_POOLING_TYPE,            uint32_t(h.pooling_type));
    kv(LLM_KV_LOGIT_SCALE,             h.f_logit_scale);
    kv(LLM_KV_DECODER_START_TOKEN_ID,  h.dec_start_token_id);
    kv(LLM_KV_DECODER_BLOCK_COUNT,     h.dec_n_layer);
    kv(LLM_KV_ATTN_LOGIT_SOFTCAPPING,   h.f_attn_logit_softcapping);
    kv(LLM_KV_ROUTER_LOGIT_SOFTCAPPING, h.f_router_logit_softcapping);
    kv(LLM_KV_ROUTER_HIDDEN_SIZE,       h.n_router_hidden);
    kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,  h.f_final_logit_softcapping);
    kv(LLM_KV_SWIN_NORM,                h.swin_norm);
    kv(LLM_KV_RESCALE_EVERY_N_LAYERS,   h.rescale_every_n_layers);
    kv(LLM_KV_TIME_MIX_EXTRA_DIM,       h.time_mix_extra_dim);
    kv(LLM_KV_TIME_DECAY_EXTRA_DIM,     h.time_decay_extra_dim);
    kv(LLM_KV_RESIDUAL_SCALE,           h.f_residual_scale);
    kv(LLM_KV_EMBEDDING_SCALE,          h.f_embedding_scale);
    kv(LLM_KV_HRM_LAYERS_PER_STACK,     h.n_hrm_layers_per_stack);
    kv(LLM_KV_HRM_H_CYCLES,             h.n_hrm_h_cycles);
    kv(LLM_KV_HRM_L_CYCLES,             h.n_hrm_l_cycles);
    kv(LLM_KV_HRM_PREFIX_LM,            h.hrm_prefix_lm);
    kv(LLM_KV_METIS_PASS_COUNT,         h.metis_n_pass);
    kv(LLM_KV_METIS_MEMORY_LENGTH,      h.metis_n_mem);
    kv(LLM_KV_METIS_ROUTE_LENGTH,       h.metis_n_route);
    kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, h.metis_cont_limit);
    if (h.final_logit_sigmoid_capping[0] != 0.0f) {
        kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, h.final_logit_sigmoid_capping);
    }
    kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH, h.n_mudd_ff);
    kv(LLM_KV_MUDD_TAP_COUNT,           h.n_mudd_taps);
    if (h.n_mudd_taps > 0) {
        kv(LLM_KV_MUDD_TAP_INDICES, head<int32_t>(h.mudd_tap_idx, h.n_layer() * h.n_mudd_taps));
    }
    kv(LLM_KV_TOKEN_SHIFT_COUNT,         h.token_shift_count);
    kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP, h.n_moe_layer_step);

    kv_per_layer(LLM_KV_ATTENTION_HEAD_COUNT,    h.n_head_arr);
    kv_per_layer(LLM_KV_ATTENTION_HEAD_COUNT_KV, h.n_head_kv_arr);
    kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,          h.f_max_alibi_bias);
    kv(LLM_KV_ATTENTION_CLAMP_KQV,               h.f_clamp_kqv);
    kv(LLM_KV_ATTENTION_KEY_LENGTH,              h.n_embd_head_k_full);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH,            h.n_embd_head_v_full);
    kv(LLM_KV_ATTENTION_LAYERNORM_EPS,           h.f_norm_eps);
    kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       h.f_norm_rms_eps);
    kv(LLM_KV_POST_NORM_EPS,                     h.f_post_norm_eps);
    kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,     h.f_norm_rms_eps_latent);
    kv(LLM_KV_ATTENTION_GROUPNORM_EPS,           h.f_norm_group_eps);
    kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,        h.n_norm_groups);
    kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      h.n_value_expert);
    kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, h.n_value_expert_used);
    kv(LLM_KV_ATTENTION_CAUSAL,                  h.causal_attn);
    kv(LLM_KV_ATTENTION_Q_LORA_RANK,             h.n_lora_q);
    kv(LLM_KV_ATTENTION_KV_LORA_RANK,            h.n_lora_kv);
    kv(LLM_KV_ATTENTION_DECAY_LORA_RANK,         h.n_lora_decay);
    kv(LLM_KV_ATTENTION_ICLR_LORA_RANK,          h.n_lora_iclr);
    kv(LLM_KV_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK, h.n_lora_value_res_mix);
    kv(LLM_KV_ATTENTION_GATE_LORA_RANK,          h.n_lora_gate);
    kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT,  h.n_rel_attn_bkts);
    kv_per_layer(LLM_KV_ATTENTION_ROPE_PATTERN,  h.rope_pattern);
    kv(LLM_KV_ATTENTION_SLIDING_WINDOW,          h.n_swa);
    if (h.swa_type != LLAMA_SWA_TYPE_NONE) {
        // always an array: the loaders take a single value for a period
        kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, head<uint32_t>(h.is_swa_impl, h.n_layer_all));
    }
    kv(LLM_KV_ATTENTION_SCALE,              h.f_attention_scale);
    kv(LLM_KV_ATTENTION_XSA_EPS,            h.f_xsa_eps);
    kv(LLM_KV_ATTENTION_OUTPUT_SCALE,       h.f_attn_out_scale);
    kv(LLM_KV_ATTENTION_VALUE_SCALE,        h.f_attn_value_scale);
    kv(LLM_KV_ATTENTION_TEMPERATURE_LENGTH, h.attn_temp_length);
    kv(LLM_KV_ATTENTION_TEMPERATURE_SCALE,  h.f_attn_temp_scale);
    kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,       h.n_embd_head_k_mla_impl);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,     h.n_embd_head_v_mla_impl);
    kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       h.n_embd_head_k_swa);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     h.n_embd_head_v_swa);
    kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   h.n_embd_head_k_mla_swa);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, h.n_embd_head_v_mla_swa);
    kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     h.n_lora_kv_swa);
    kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   h.indexer_n_head);
    kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   h.indexer_head_size);
    kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        h.indexer_top_k);
    kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   h.indexer_block_size);
    kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        h.indexer_kpool);
    kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, h.indexer_kpool_select_tail);
    kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, h.indexer_local_blocks);
    kv_per_layer(LLM_KV_ATTENTION_INDEXER_TYPES, h.is_indexer_full_impl);
    if (h.n_layer_kv_from_start >= 0) {
        kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS, uint32_t(h.n_layer_all - h.n_layer_kv_from_start));
    } else {
        bool shares_kv = false;
        for (uint32_t il = 0; il < h.n_layer() && !shares_kv; il++) {
            shares_kv = h.kv_source(il) != il;
        }
        if (shares_kv) {
            kv_per_layer(LLM_KV_ATTENTION_KV_SOURCE_MAP, h.kv_source_impl);
        }
    }
    kv_per_layer(LLM_KV_ATTENTION_RECURRENT_LAYERS, h.is_recr_impl);
    if (h.n_relative > 0) {
        kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,  h.n_relative);
        kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,  h.n_relative_extent);
        kv(LLM_KV_ATTENTION_QK_CLIP,          h.f_qk_clip);
        kv(LLM_KV_ATTENTION_RELATIVE_CLIP,    h.f_relative_clip);
        kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,  h.n_log_scale_floor);
        kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,  h.f_log_scale_alpha);
    }
    kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,      h.dsv4_o_group_count);
    kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,        h.dsv4_o_lora_rank);
    kv(LLM_KV_ATTENTION_PASS_LORA_RANK,          h.metis_pass_lora_rank);
    kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, h.dsv4_compress_rope_base);
    if (m.arch == LLM_ARCH_DEEPSEEK4 || (h.dsv4_hc_mult > 0 && m.arch != LLM_ARCH_XING4_0)) {
        // their loaders want one ratio per layer, nextn layers included
        kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, head<uint32_t>(h.dsv4_compress_ratios, h.n_layer_all));
    } else {
        kv_per_layer(LLM_KV_ATTENTION_COMPRESS_RATIOS, h.dsv4_compress_ratios);
    }
    kv(LLM_KV_HYPER_CONNECTION_COUNT,               h.dsv4_hc_mult);
    kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, h.dsv4_hc_sinkhorn_iters);
    kv(LLM_KV_HYPER_CONNECTION_EPSILON,             h.dsv4_hc_eps);
    kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE,           h.hc_magnitude);
    kv(LLM_KV_HASH_LAYER_COUNT,                     h.dsv4_hash_layer_count);
    kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,            h.hc_low_rank);

    if (m.arch == LLM_ARCH_DEEPSEEK41) {
        // the layers that are their own source
        std::vector<uint32_t> kv_layers, indexer_layers;
        for (uint32_t il = 0; il < h.n_layer(); il++) {
            if (h.dsv41_kv_src[il] == (int32_t) il) {
                kv_layers.push_back(il);
            }
            if (h.dsv41_topk_src[il] == (int32_t) il) {
                indexer_layers.push_back(il);
            }
        }
        kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,      kv_layers);
        kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS, indexer_layers);
        if (h.dsv41_cand_src >= 0) {
            kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, h.dsv41_cand_src);
            kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, h.dsv41_cand_topk_blocks);
            kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   h.dsv41_cand_block_size);
        }
    }

    const bool is_hy_flash = m.arch == LLM_ARCH_HY_V4_FLASH;
    if (h.ple_n_heads > 0) {
        if (is_hy_flash || m.arch == LLM_ARCH_DEEPSEEK41) {
            kv(LLM_KV_ENGRAM_PAD_TOKEN_ID, h.engram_pad_id);
            kv(LLM_KV_ENGRAM_TOKEN_MAP,    m.engram_token_map);
        }

        std::vector<uint32_t> ple_layers;
        for (uint32_t il = 0; il < h.n_layer_all; il++) {
            if (h.is_ple_impl[il]) {
                ple_layers.push_back(il);
            }
        }
        const size_t n_heads = h.ple_n_modules * h.ple_n_heads;
        kv(LLM_KV_PLE_LAYERS,          ple_layers);
        kv(LLM_KV_PLE_NGRAM_SIZE,      h.ple_ngram_size);
        kv(LLM_KV_PLE_HEADS_PER_NGRAM, h.ple_heads_per_ngram);
        kv(LLM_KV_PLE_CONV_KERNEL,     h.ple_conv_kernel);
        kv(LLM_KV_PLE_EOS_TOKEN_ID,    h.ple_eos_token_id);
        kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, h.ple_head_dim);
        kv(LLM_KV_PLE_LAYER_MULTIPLIERS, is_hy_flash
                ? m.engram_multipliers
                : head<uint64_t>(h.ple_layer_multipliers, h.ple_n_modules * h.ple_ngram_size));
        kv(LLM_KV_PLE_HEAD_OFFSETS,     head<uint64_t>(h.ple_head_offsets,     n_heads));
        kv(LLM_KV_PLE_HEAD_VOCAB_SIZES, head<uint64_t>(h.ple_head_vocab_sizes, n_heads));
    }

    kv(LLM_KV_ROPE_DIMENSION_COUNT,     h.n_rot_full);
    kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, h.n_rot_swa);
    kv(LLM_KV_ROPE_DIMENSION_SECTIONS,  h.rope_sections);
    kv(LLM_KV_ROPE_SECTION_ORDER,       llama_rope_section_order_name(h.rope_section_order));
    kv(LLM_KV_ROPE_FREQ_BASE,           h.rope_freq_base_train);
    kv(LLM_KV_ROPE_FREQ_BASE_SWA,       h.rope_freq_base_train_swa);
    kv(LLM_KV_ROPE_SCALING_TYPE,        llama_rope_scaling_type_name(h.rope_scaling_type_train));
    // the file holds the inverse of the frequency scale, 0 for no scaling
    kv(LLM_KV_ROPE_SCALING_FACTOR,      h.rope_freq_scale_train == 1.0f ? 0.0f : 1.0f / h.rope_freq_scale_train);
    kv(LLM_KV_ROPE_SCALING_ATTN_FACTOR, h.rope_attn_factor);
    kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, h.n_ctx_orig_yarn);
    kv(LLM_KV_ROPE_SCALING_FINETUNED,   h.rope_finetuned);
    kv(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,     h.rope_yarn_log_mul);
    kv(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  h.yarn_ext_factor);
    kv(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, h.yarn_attn_factor);
    kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   h.yarn_beta_fast);
    kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   h.yarn_beta_slow);

    kv(LLM_KV_SSM_INNER_SIZE,     h.ssm_d_inner);
    kv(LLM_KV_SSM_CONV_KERNEL,    h.ssm_d_conv);
    kv(LLM_KV_SSM_STATE_SIZE,     h.ssm_d_state);
    kv(LLM_KV_SSM_TIME_STEP_RANK, h.ssm_dt_rank);
    kv(LLM_KV_SSM_GROUP_COUNT,    h.ssm_n_group);
    kv(LLM_KV_SSM_DT_B_C_RMS,     h.ssm_dt_b_c_rms);
    kv(LLM_KV_SSM_NORM_EPS,       h.ssm_norm_eps);

    kv(LLM_KV_KDA_HEAD_DIM,         h.n_embd_head_kda);
    kv(LLM_KV_KDA_SAFE_GATE,        h.kda_safe_gate);
    kv(LLM_KV_KDA_GATE_LOWER_BOUND, h.kda_gate_lower_bound);

    kv(LLM_KV_WKV_HEAD_SIZE, h.wkv_head_size);

    kv(LLM_KV_TOKENIZER_MODEL,            vocab.get_tokenizer_model());
    kv(LLM_KV_TOKENIZER_PRE,              vocab.get_tokenizer_pre());
    kv(LLM_KV_TOKENIZER_LIST,             tokens);
    kv(LLM_KV_TOKENIZER_TOKEN_TYPE,       token_types);
    kv(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, vocab.n_token_types());
    kv(LLM_KV_TOKENIZER_SCORES,           scores);
    kv(LLM_KV_TOKENIZER_MERGES,           vocab.get_bpe_merges());
    kv_token(LLM_KV_TOKENIZER_BOS_ID, vocab.token_bos());
    kv_token(LLM_KV_TOKENIZER_EOS_ID, vocab.token_eos());
    kv_token(LLM_KV_TOKENIZER_EOT_ID, vocab.token_eot());
    kv_token(LLM_KV_TOKENIZER_EOM_ID, vocab.token_eom());
    kv_token(LLM_KV_TOKENIZER_UNK_ID, vocab.token_unk());
    kv_token(LLM_KV_TOKENIZER_SEP_ID, vocab.token_sep());
    kv_token(LLM_KV_TOKENIZER_PAD_ID, vocab.token_pad());
    kv(LLM_KV_TOKENIZER_ADD_BOS,              vocab.get_add_bos());
    kv(LLM_KV_TOKENIZER_ADD_EOS,              vocab.get_add_eos());
    kv(LLM_KV_TOKENIZER_ADD_SEP,              vocab.get_add_sep());
    kv(LLM_KV_TOKENIZER_ADD_PREFIX,           vocab.get_add_space_prefix());
    kv(LLM_KV_TOKENIZER_REMOVE_EXTRA_WS,      vocab.get_remove_extra_whitespaces());
    kv(LLM_KV_TOKENIZER_CLEAN_SPACES,         vocab.get_clean_spaces());
    kv(LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP, vocab.get_precompiled_charsmap());
    kv_token(LLM_KV_TOKENIZER_FIM_PRE_ID, vocab.token_fim_pre());
    kv_token(LLM_KV_TOKENIZER_FIM_SUF_ID, vocab.token_fim_suf());
    kv_token(LLM_KV_TOKENIZER_FIM_MID_ID, vocab.token_fim_mid());
    kv_token(LLM_KV_TOKENIZER_FIM_PAD_ID, vocab.token_fim_pad());
    kv_token(LLM_KV_TOKENIZER_FIM_REP_ID, vocab.token_fim_rep());
    kv_token(LLM_KV_TOKENIZER_FIM_SEP_ID, vocab.token_fim_sep());

    kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   h.posnet.n_embd);
    kv(LLM_KV_POSNET_BLOCK_COUNT,        h.posnet.n_layer);
    kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, h.convnext.n_embd);
    kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      h.convnext.n_layer);

    kv(LLM_KV_CLASSIFIER_OUTPUT_LABELS, m.classifier_labels);

    kv(LLM_KV_SHORTCONV_L_CACHE, h.n_shortconv_l_cache);

    kv(LLM_KV_XIELU_ALPHA_N, h.xielu_alpha_n);
    kv(LLM_KV_XIELU_ALPHA_P, h.xielu_alpha_p);
    kv(LLM_KV_XIELU_BETA,    h.xielu_beta);
    kv(LLM_KV_XIELU_EPS,     h.xielu_eps);

    kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         h.attn_res_block_size);
    kv(LLM_KV_ACTIVATION_SITU_BETA,        h.situ_beta);
    kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, h.situ_linear_beta);

    kv(LLM_KV_DENSE_2_FEAT_IN,  h.dense_2_feat_in);
    kv(LLM_KV_DENSE_2_FEAT_OUT, h.dense_2_feat_out);
    kv(LLM_KV_DENSE_3_FEAT_IN,  h.dense_3_feat_in);
    kv(LLM_KV_DENSE_3_FEAT_OUT, h.dense_3_feat_out);
}

void llama_model_saver::add_tensors_from_model() {
    const llama_model & m = *model;

    // a model whose output is tied to the token embeddings holds that tensor once, and it is added as the output
    if (m.output != nullptr && strcmp(m.output->name, m.tok_embd->name) != 0) {
        add_tensor(m.tok_embd);
    }
    for (const ggml_tensor * tensor : {
            m.type_embd, m.pos_embd, m.tok_norm, m.tok_norm_b, m.output_norm, m.output_norm_b, m.output, m.output_b,
            m.output_norm_enc, m.output_res_score, m.output_res_query, m.nextn_proj_pre, m.nextn_proj_post,
            m.cls, m.cls_b, m.cls_out, m.cls_out_b, m.cls_norm, m.hrm_z_l_init, m.stream_embd,
            m.depth_mem_state_write, m.depth_mem_meta_write, m.depth_mem_entry_bias, m.depth_mem_query,
            m.depth_mem_query_b, m.depth_mem_key, m.depth_mem_key_b, m.depth_mem_value, m.depth_mem_value_b,
            m.depth_mem_out, m.depth_mem_out_b, m.depth_mem_route_state, m.depth_mem_route_retr,
            m.depth_mem_route_diff, m.depth_mem_route_hist, m.depth_mem_route_b, m.depth_mem_stream_gate,
            m.depth_mem_stream_gate_b, m.cont_hidden_state, m.cont_hidden_retr, m.cont_hidden_diff,
            m.cont_hidden_route, m.cont_hidden_b, m.cont_output, m.cont_output_b, m.hc_head_fn, m.hc_head_base,
            m.hc_head_scale, m.per_layer_tok_embd, m.per_layer_tok_embd_s, m.per_layer_model_proj,
            m.per_layer_proj_norm, m.value_embd, m.hc_head_norm, m.hc_head_down, m.hc_head_up, m.res_scale_in,
            m.res_scale_in_b }) {
        add_tensor(tensor);
    }

    // Every member of llama_layer is a tensor pointer. Looped architectures hold one tensor in several layers,
    // which is added once; another tensor under a name that is already added still asserts.
    static_assert(sizeof(llama_layer) % sizeof(ggml_tensor *) == 0, "llama_layer holds tensor pointers only");
    std::unordered_set<const ggml_tensor *> seen;
    for (const llama_layer & layer : m.layers) {
        const auto * slots = reinterpret_cast<const ggml_tensor * const *>(&layer);
        for (size_t i = 0; i < sizeof(layer) / sizeof(*slots); i++) {
            if (slots[i] && seen.insert(slots[i]).second) {
                add_tensor(slots[i]);
            }
        }
    }

    // the maps are unordered: sorted by name, the file does not depend on their order
    std::vector<const ggml_tensor *> scales;
    for (const auto * scale_map : { &m.w_scales.scale, &m.w_scales.input_scale }) {
        for (const auto & entry : *scale_map) {
            if (seen.insert(entry.second).second) {
                scales.push_back(entry.second);
            }
        }
    }
    std::sort(scales.begin(), scales.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
        return strcmp(a->name, b->name) < 0;
    });
    for (const auto * scale : scales) {
        add_tensor(scale);
    }
}

void llama_model_saver::save(const std::string & path_model) {
    gguf_write_to_file(gguf_ctx, path_model.c_str(), false);
}

// llama.cpp is written apart from this file and may define the entry point itself: its definition then replaces
// this weak one
#if defined(__GNUC__)
__attribute__((weak))
#endif
void llama_model_save_to_file(const struct llama_model * model, const char * path_model) {
    llama_model_saver saver(model);
    saver.add_kv_from_model();
    saver.add_tensors_from_model();
    saver.save(path_model);
}
