#pragma once

#include "llama.h"

#include <array>
#include <bitset>
#include <cassert>
#include <cmath>

#define LLAMA_MAX_LAYERS  512
#define LLAMA_MAX_EXPERTS 1024
#define LLAMA_MAX_PLE_NGRAM 8
#define LLAMA_MAX_PLE_HEADS 64

enum llama_expert_gating_func_type {
    LLAMA_EXPERT_GATING_FUNC_TYPE_NONE           = 0,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX        = 1,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID        = 2,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3, // softmax of the router weights, not of the logits
    LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS  = 4,
};

enum llama_swa_type {
    LLAMA_SWA_TYPE_NONE      = 0,
    LLAMA_SWA_TYPE_STANDARD  = 1,
    LLAMA_SWA_TYPE_CHUNKED   = 2,
    LLAMA_SWA_TYPE_SYMMETRIC = 3,
};

// which layers drop the causal mask after llama_set_causal_attn(ctx, false)
enum llama_non_causal_type {
    LLAMA_NON_CAUSAL_TYPE_ALL        = 0, // every layer, SWA window still applied
    LLAMA_NON_CAUSAL_TYPE_SWA_ONLY   = 1, // SWA layers only
    LLAMA_NON_CAUSAL_TYPE_SWA_FULL   = 2, // every layer, no SWA window inside the current ubatch
    LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY = 3, // dense layers only
};

// which position slot feeds each M-RoPE section
enum llama_rope_section_order {
    LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED = -1,
    LLAMA_ROPE_SECTION_ORDER_TYXZ        = 0, // slot i feeds section i
    LLAMA_ROPE_SECTION_ORDER_ZYXT        = 1,
};

// defined in llama-graph.h
enum llm_ffn_op_type : int;

struct llama_hparams_posnet {
    uint32_t n_embd;
    uint32_t n_layer;
};

struct llama_hparams_convnext {
    uint32_t n_embd;
    uint32_t n_layer;
};

// Members named *_impl or *_arr are read through the getter of the same name without the suffix.
struct llama_hparams {
    template <typename T> using per_layer = std::array<T, LLAMA_MAX_LAYERS>;

    bool vocab_only, rope_finetuned, use_par_res, swin_norm;
    bool norm_before_residual = false, norm_before_fc = false;

    uint32_t n_ctx_train, n_embd, n_layer_all;
    uint32_t n_layer_nextn = 0;
    uint32_t n_layer_decision = 0; // trailing blocks of the decision head

    int32_t  router_layer = -1; // granite-switch: KV layer holding the per-token adapter choice, -1 = none
    uint32_t n_expert = 0, n_rel_attn_bkts = 0, n_value_expert = 0, n_value_expert_used = 0;

    int32_t n_layer_kv_from_start = -1; // >= 0: only that many leading layers have a KV cache

    per_layer<uint32_t> kv_source_impl; // layer whose KV cache layer il reads (il itself = own cache)

    // head and RoPE sizes of dense (full) and of SWA layers
    uint32_t n_embd_head_k_full, n_embd_head_v_full, n_embd_head_k_swa, n_embd_head_v_swa;
    uint32_t n_rot_full, n_rot_swa;

    uint32_t n_embd_head_k_mla_impl = 0, n_embd_head_v_mla_impl = 0;

    struct llama_hparams_posnet   posnet;
    struct llama_hparams_convnext convnext;

    uint32_t n_shortconv_l_cache = 0, n_sconv_channels = 0;

    per_layer<uint32_t> n_head_arr, n_head_kv_arr, n_ff_arr, n_ff_exp_arr, n_expert_used_arr;

    uint32_t n_layer_dense_lead = 0, n_lora_q = 0, n_lora_kv = 0, n_ff_shexp = 0, n_ff_chexp = 0;
    uint32_t n_expert_shared = 0, n_norm_groups = 0, n_expert_groups = 0, n_group_used = 0, n_group_experts = 0;

    uint32_t n_lora_kv_swa = 0, n_embd_head_k_mla_swa = 0, n_embd_head_v_mla_swa = 0;

    float    expert_group_scale      = 0.05f;
    float    expert_weights_scale    = 0.0f;
    bool     expert_weights_norm     = false;
    float    expert_weights_norm_eps = 0.0f; // > 0: weights / (sum + eps), otherwise the sum is clamped
    bool     expert_router_f32       = false;
    uint32_t expert_gating_func      = LLAMA_EXPERT_GATING_FUNC_TYPE_NONE;
    uint32_t moe_every_n_layers = 0, moe_latent_size = 0;

    float f_norm_eps, f_norm_rms_eps, f_norm_group_eps;
    float f_norm_rms_eps_latent = 0.0f, f_post_norm_eps = 0.0f;

    float f_attn_logit_softcapping = 50.0f, f_router_logit_softcapping = 30.0f, f_final_logit_softcapping = 30.0f;

    // RWKV
    uint32_t rescale_every_n_layers = 0, time_mix_extra_dim = 0, time_decay_extra_dim = 0, wkv_head_size = 0;
    uint32_t token_shift_count = 2;
    uint32_t n_lora_decay = 0, n_lora_iclr = 0, n_lora_value_res_mix = 0, n_lora_gate = 0;

    float rope_attn_factor = 1.0f;
    float rope_freq_base_train;
    float rope_freq_base_train_swa = 10000.0f;
    float rope_freq_scale_train;
    float rope_freq_scale_train_swa = 1.0f;
    float rope_scaling_alpha = 0.0f;

    uint32_t n_ctx_orig_yarn;
    float    rope_yarn_log_mul = 0.0f;

    float yarn_ext_factor = -1.0f, yarn_attn_factor = 1.0f, yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f;

    std::array<int, 4> rope_sections;

    enum llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ;

    per_layer<uint32_t> rope_pattern; // 0 = layer without RoPE

    llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;
    uint32_t n_swa = 0; // window size

    llama_non_causal_type non_causal_type = LLAMA_NON_CAUSAL_TYPE_ALL;

    per_layer<uint32_t> is_swa_impl, is_recr_impl;

    // state space models
    uint32_t ssm_d_conv = 0, ssm_d_inner = 0, ssm_d_state = 0, ssm_dt_rank = 0, ssm_n_group = 0;
    float    ssm_norm_eps = 0.0f; // 0 = f_norm_rms_eps

    uint32_t n_embd_head_la = 0;

    uint32_t n_embd_head_kda = 0;
    bool     kda_safe_gate = false;

    uint32_t n_cca_qk = 0; // q + k channels of the ZAYA1 CCA conv state

    uint32_t n_router_hidden = 0;

    uint32_t n_expert_latent = 0;     // 0 = experts run at n_embd
    uint32_t attn_res_block_size = 0; // 0 = no cross-layer attention residuals
    float    kda_gate_lower_bound = -INFINITY;
    float    situ_beta = 1.0f;
    float    situ_linear_beta = 0.0f; // 0 = off

    uint32_t n_hrm_layers_per_stack = 0, n_hrm_h_cycles = 0, n_hrm_l_cycles = 0;
    bool     hrm_prefix_lm = false;

    uint32_t metis_n_pass = 0, metis_n_mem = 0, metis_n_route = 0, metis_pass_lora_rank = 0;
    float    metis_cont_limit = 0.0f;

    float    f_xsa_eps = 0.0f;
    std::array<float, 3> final_logit_sigmoid_capping = {}; // scale, shift, temperature
    uint32_t n_mudd_ff = 0, n_mudd_taps = 0;
    per_layer<int32_t> mudd_tap_idx; // [n_layer][n_mudd_taps], -1 = no mixing

    uint32_t n_relative = 0, n_relative_extent = 0, n_vocab_unpadded = 0, n_vocab_padded = 0, n_log_scale_floor = 0;
    float    f_log_scale_alpha = 0.0f, f_qk_clip = 0.0f, f_relative_clip = 0.0f;

    bool ssm_dt_b_c_rms = false;

    float f_clamp_kqv = 0.0f, f_max_alibi_bias = 0.0f, f_logit_scale = 0.0f;

    float f_residual_scale = 0.0f, f_embedding_scale = 0.0f, f_attention_scale = 0.0f;

    float    f_attn_out_scale = 0.0f;
    uint32_t attn_temp_length = 0;

    float f_attn_value_scale = 0.0f;

    bool causal_attn = true, use_alibi = false, attn_soft_cap = false, use_kq_norm = false;

    uint32_t n_cls_out = 1;

    uint32_t n_embd_inp_impl     = 0; // 0 = n_embd (plus the deepstack embeddings)
    uint32_t n_embd_inp_enc_impl = 0; // 0 = n_embd_inp()
    uint32_t n_embd_out_impl     = 0; // 0 = n_embd

    uint32_t dflash_block_size = 0, dflash_conv_kernel_size = 0, dflash_conv_group_size = 0;
    uint32_t dflash_selector_rank = 0, dflash_selector_top_k = 0;
    bool     dflash_softcap_post = false; // softcap the selector scores instead of the logits
    bool     dspark_f_rnn = false;
    uint32_t lilicorr_hidden_size = 0, lilicorr_candidate_topk = 0, lilicorr_num_heads = 0, lilicorr_layers = 0;
    float    lilicorr_vector_eps = 0.0f, lilicorr_logit_scale = 0.0f;

    uint32_t n_moe_layer_step = 0;
    uint32_t n_no_rope_layer_step = 4;
    uint32_t n_attn_temp_floor_scale = 0;
    float    f_attn_temp_scale = 0.0f, f_attn_temp_offset = 0.0f;
    bool     attn_temp_pow = false; // (1 + (pos + offset) / floor_scale) ^ scale instead of the log form

    uint32_t n_tokens_delay = 0; // realtime models: tokens the output lags behind the audio input

    bool classifier_free_guidance = false;

    // gemma3n
    uint32_t n_altup = 4, i_altup_act = 0, laurel_rank = 64, n_embd_altup = 256;

    uint32_t dense_2_feat_in = 0, dense_2_feat_out = 0, dense_3_feat_in = 0, dense_3_feat_out = 0;

    per_layer<float> xielu_alpha_n, xielu_alpha_p, xielu_beta, xielu_eps;

    uint32_t indexer_n_head = 0, indexer_head_size = 0, indexer_top_k = 0, indexer_kpool = 0;
    bool     indexer_kpool_select_tail = true;
    uint32_t indexer_kpool_row = 3; // head-size slots per cached indexer row, the last holds the pooled key
    bool     indexer_kpool_by_order = false; // pools are consecutive cells, not runs of consecutive positions
    uint32_t indexer_block_size = 0, indexer_local_blocks = 0;

    per_layer<uint32_t> is_indexer_full_impl; // 0 = shared: reuses the top-k of the previous full layer

    uint32_t dsv4_o_group_count = 0, dsv4_o_lora_rank = 0, dsv4_hc_mult = 0;
    bool     dsv4_hc_single_pass = false;
    uint32_t dsv4_hc_sinkhorn_iters = 0, dsv4_hash_layer_count = 0;
    float    dsv4_compress_rope_base = 0.0f, dsv4_hc_eps = 0.0f;
    per_layer<uint32_t> dsv4_compress_ratios;

    per_layer<int32_t> dsv41_kv_src, dsv41_topk_src; // source layer, -1 = none
    int32_t  dsv41_cand_src = -1;                    // -1 = no candidate block selection
    uint32_t dsv41_cand_topk_blocks = 0, dsv41_cand_block_size = 0;

    uint32_t hc_low_rank = 0; // 0 = full rank
    float    hc_magnitude = 0.0f;

    uint32_t ple_ngram_size = 0, ple_heads_per_ngram = 0, ple_conv_kernel = 0;
    uint32_t ple_n_heads = 0; // (ngram_size - 1) * heads_per_ngram
    uint32_t ple_head_dim = 0, ple_eos_token_id = 0;
    uint32_t ple_image_token_id = 0;                // 0 = the loader falls back to EOS
    llama_token ple_embd_token = LLAMA_TOKEN_NULL;  // id recorded in the KV cells at embedding positions
    uint32_t ple_n_modules = 1;                     // hash constant sets: 1 shared, or 1 per PLE layer
    uint32_t engram_pad_id = 0;                     // index into llama_model::engram_token_map
    std::bitset<LLAMA_MAX_LAYERS> is_ple_impl;
    std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> ple_layer_multipliers;
    std::array<uint32_t, LLAMA_MAX_PLE_HEADS> ple_head_offsets, ple_head_vocab_sizes;

    bool is_ple(uint32_t il) const;

    // rows of PLE conv history, 0 without a PLE module
    uint32_t ple_conv_state() const;

    uint32_t n_deepstack_layers = 0; // number of distinct deepstack embeddings, counted by n_embd_inp()

    per_layer<int32_t> deepstack_mapping_arr; // input embedding index injected at the layer, -1 = none

    uint32_t n_embd_per_layer = 0;

    llama_token dec_start_token_id = LLAMA_TOKEN_NULL;
    uint32_t    dec_n_layer        = 0;

    enum llama_pooling_type      pooling_type            = LLAMA_POOLING_TYPE_NONE;
    enum llama_pooling_type      pooling_type_cls        = LLAMA_POOLING_TYPE_UNSPECIFIED;
    enum llama_rope_type         rope_type               = LLAMA_ROPE_TYPE_NONE;
    enum llama_rope_scaling_type rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_NONE;

    enum llm_ffn_op_type llm_ffn_op;
    enum ggml_unary_op   act_cls = GGML_UNARY_OP_TANH;

    per_layer<float> swiglu_clamp_exp, swiglu_clamp_shexp, swiglu_clamp;

    // Every n_pattern-th layer is dense and the rest SWA; dense_first puts the dense layer at the start of each
    // group instead of its end. n_pattern 0 = all SWA, 1 = all dense.
    void set_swa_pattern(uint32_t n_pattern, bool dense_first = false);

    bool is_swa_any() const;

    bool is_swa(uint32_t il) const;

    bool is_indexer_full(uint32_t il) const;

    // as set_swa_pattern, with recurrent in place of SWA
    void set_recr_pattern(uint32_t n_pattern, bool dense_first = false);

    bool is_recr(uint32_t il) const;

    uint32_t n_head(uint32_t il = 0) const;

    uint32_t n_head_kv(uint32_t il = 0) const;

    uint32_t n_ff(uint32_t il = 0) const;

    uint32_t n_ff_exp(uint32_t il = 0) const;

    uint32_t n_expert_used(uint32_t il = 0) const;

    uint32_t n_expert_used_max() const;

    uint32_t n_gqa(uint32_t il = 0) const;

    uint32_t n_rot(uint32_t il = 0) const;

    uint32_t n_embd_inp() const;

    uint32_t n_embd_inp_enc() const;

    uint32_t n_embd_out() const;

    uint32_t n_embd_head_k(uint32_t il = 0) const;
    uint32_t n_embd_head_v(uint32_t il = 0) const;

    // head size times n_head_kv
    uint32_t n_embd_k_gqa(uint32_t il = 0) const;
    uint32_t n_embd_v_gqa(uint32_t il = 0) const;

    bool is_n_embd_k_gqa_variable() const;
    bool is_n_embd_v_gqa_variable() const;

    uint32_t n_embd_k_gqa_max() const;
    uint32_t n_embd_v_gqa_max() const;

    // dimension of the rolling state (conv or token-shift history) and of the recurrent state
    uint32_t n_embd_r() const;
    uint32_t n_embd_s() const;

    uint32_t n_pos_per_embd() const;

    bool is_mla() const;

    uint32_t n_embd_head_k_mla() const;
    uint32_t n_embd_head_v_mla() const;

    bool has_kv(uint32_t il) const;

    uint32_t kv_source(uint32_t il) const;

    bool has_rope(uint32_t il) const;

    // without the nextn layers
    uint32_t n_layer() const;

    // Whether position p0 is outside the window of p1. Inline because it runs per mask cell.
    static bool is_masked_swa(uint32_t n_swa, llama_swa_type swa_type, llama_pos p0, llama_pos p1) {
        assert(p0 >= 0 && p1 >= 0);

        const int32_t dist = p1 - p0;
        const int32_t half = (int32_t) n_swa / 2;

        switch (swa_type) {
            case LLAMA_SWA_TYPE_NONE:      return false;
            case LLAMA_SWA_TYPE_STANDARD:  return dist >= (int32_t) n_swa;
            case LLAMA_SWA_TYPE_CHUNKED:   return p0 < (llama_pos) (p1 / n_swa * n_swa);
            case LLAMA_SWA_TYPE_SYMMETRIC: return dist < -half || dist > half;
        }

        return false;
    }

    bool use_mrope() const;
};

static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");
