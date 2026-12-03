#pragma once

#include "llama.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-vocab.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_model_loader;
struct llama_model;

// Size classes of the models, as LLM_TYPE_<id>. llm_type_name() prints an id with '.' for '_', with a few exceptions.
#define LLM_TYPES(X) \
    X(14M) X(17M) X(22M) X(33M) X(47M) X(60M) X(70M) X(80M) X(109M) X(137M) X(140M) X(149M) X(160M) X(190M) X(220M) \
    X(230M) X(250M) X(256M) X(270M) X(335M) X(350M) X(360M) X(395M) X(410M) X(450M) X(475M) X(558M) X(700M) X(770M) \
    X(780M) X(950M) X(0_3B) X(0_5B) X(0_6B) X(0_8B) X(1B) X(1_2B) X(1_3B) X(1_4B) X(1_5B) X(1_6B) X(1_7B) X(1_8B) \
    X(2B) X(2_6B) X(2_8B) X(2_9B) X(3B) X(4B) X(6B) X(6_9B) X(7B) X(8B) X(9B) X(10B) X(11B) X(12B) X(13B) X(14B) \
    X(15B) X(16B) X(20B) X(26B) X(27B) X(30B) X(31B) X(32B) X(34B) X(35B) X(36B) X(40B) X(65B) X(70B) X(120B) \
    X(142B) X(236B) X(290B) X(314B) X(405B) X(456B) X(671B) X(SMALL) X(MEDIUM) X(LARGE) X(XL) X(A1_7B) X(A2_7B) \
    X(8x7B) X(8x22B) X(16x12B) X(16x3_8B) X(10B_128x3_66B) X(57B_A14B) X(816B_A42B) X(78B_A3_5B) X(17B_16E) \
    X(17B_128E) X(A13B) X(1B_A400M) X(3B_A800M) X(7B_A1B) X(8B_A1B) X(7_9B_A1_3B) X(12B_A2_5B) X(16B_A1B) \
    X(21B_A3B) X(24B_A2B) X(26B_A4B) X(29B_A4B) X(30B_A3B) X(31B_A3_5B) X(32B_A9B) X(35B_A3B) X(48B_A3B) X(75B_A9B) \
    X(80B_A3B) X(A3B) X(100B_A6B) X(102B_A12B) X(106B_A12B) X(118B_A8B) X(120B_A12B) X(122B_A10B) X(124B_A5_1B) \
    X(196B_A11B) X(230B_A10B) X(428B_A23B) X(235B_A22B) X(288B_A19B) X(300B_A47B) X(310B_A15B) X(355B_A32B) \
    X(397B_A17B) X(685B_A37B) X(744B_A40B) X(2_8T_A50B) X(320B_A18B) X(E2B) X(E4B)

enum llm_type {
    LLM_TYPE_UNKNOWN,
#define LLM_TYPE_ENUMERATOR(id) LLM_TYPE_##id,
    LLM_TYPES(LLM_TYPE_ENUMERATOR)
#undef LLM_TYPE_ENUMERATOR
};

const char * llm_type_name(llm_type type);

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type);
std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order);

// name is the activation name of the GGUF metadata; fallback is returned for an empty or unknown one
llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback);

struct llama_layer_posnet {
    ggml_tensor *norm1 = nullptr, *norm1_b = nullptr, *conv1 = nullptr, *conv1_b = nullptr, *norm2 = nullptr,
                *norm2_b = nullptr, *conv2 = nullptr, *conv2_b = nullptr, *attn_norm = nullptr,
                *attn_norm_b = nullptr, *attn_q = nullptr, *attn_q_b = nullptr, *attn_k = nullptr,
                *attn_k_b = nullptr, *attn_v = nullptr, *attn_v_b = nullptr, *attn_o = nullptr, *attn_o_b = nullptr,
                *norm = nullptr, *norm_b = nullptr;
};

struct llama_layer_convnext {
    ggml_tensor *dw = nullptr, *dw_b = nullptr, *norm = nullptr, *norm_b = nullptr, *pw1 = nullptr, *pw1_b = nullptr,
                *pw2 = nullptr, *pw2_b = nullptr, *gamma = nullptr;
};

struct llama_layer_shortconv {
    ggml_tensor *in_proj = nullptr, *conv = nullptr, *out_proj = nullptr;
};

struct llama_layer_zaya1 {
    ggml_tensor *cca_conv_grp = nullptr, *cca_conv_grp_b = nullptr, *cca_temp = nullptr, *attn_res_hs = nullptr,
                *ffn_res_hs = nullptr, *router_eda = nullptr, *router_norm = nullptr, *router_fc1 = nullptr,
                *router_fc1_b = nullptr, *router_fc2 = nullptr, *router_fc2_b = nullptr, *router_out = nullptr;
};

struct llama_layer_nextn {
    ggml_tensor *eh_proj = nullptr, *embed_tokens = nullptr, *enorm = nullptr, *hnorm = nullptr,
                *shared_head_head = nullptr, *shared_head_norm = nullptr, *hc_head_norm = nullptr,
                *hc_head_down = nullptr, *hc_head_up = nullptr;
};

struct llama_layer_switch_lora {
    ggml_tensor *a_q = nullptr, *b_q = nullptr, *a_k = nullptr, *b_k = nullptr, *a_v = nullptr, *b_v = nullptr,
                *a_o = nullptr, *b_o = nullptr, *a_gate = nullptr, *b_gate = nullptr, *a_up = nullptr,
                *b_up = nullptr, *a_down = nullptr, *b_down = nullptr;
};

struct llama_layer {
    ggml_tensor *attn_norm = nullptr, *attn_norm_b = nullptr, *attn_norm_2 = nullptr, *attn_norm_2_b = nullptr,
                *attn_q_norm = nullptr, *attn_q_norm_b = nullptr, *attn_k_norm = nullptr, *attn_k_norm_b = nullptr,
                *attn_out_norm = nullptr, *attn_out_norm_b = nullptr, *attn_q_a_norm = nullptr,
                *attn_kv_a_norm = nullptr, *attn_sub_norm = nullptr, *attn_post_norm = nullptr,
                *ffn_sub_norm = nullptr, *attn_norm_cross = nullptr, *attn_norm_enc = nullptr, *ssm_norm = nullptr,
                *ssm_dt_norm = nullptr, *ssm_b_norm = nullptr, *ssm_c_norm = nullptr, *wq = nullptr, *wk = nullptr,
                *wv = nullptr, *k_cache_s = nullptr, *v_cache_s = nullptr, *wo = nullptr, *wqkv = nullptr,
                *wg = nullptr, *wq_a = nullptr, *wq_b = nullptr, *wkv_a_mqa = nullptr, *wkv_b = nullptr,
                *wkv = nullptr, *wk_b = nullptr, *wv_b = nullptr, *wqkv_b = nullptr, *wo_a = nullptr,
                *wo_b = nullptr, *wq_cross = nullptr, *wk_cross = nullptr, *wv_cross = nullptr, *wo_cross = nullptr,
                *wq_enc = nullptr, *wk_enc = nullptr, *wv_enc = nullptr, *wo_enc = nullptr, *wqkv_gate = nullptr,
                *wqkv_gate_b = nullptr, *attn_v_gate = nullptr, *attn_v_gate_b = nullptr, *attn_v_exps = nullptr,
                *attn_rel_b = nullptr, *attn_rel_b_enc = nullptr, *attn_rel_b_cross = nullptr, *ffn_norm = nullptr,
                *ffn_norm_b = nullptr, *ffn_post_norm = nullptr, *ffn_post_norm_1 = nullptr,
                *ffn_post_norm_2 = nullptr, *ffn_pre_norm_2 = nullptr, *ffn_norm_ada_down = nullptr,
                *ffn_norm_ada_up = nullptr, *layer_out_norm = nullptr, *layer_out_norm_b = nullptr,
                *ffn_norm_exps = nullptr, *ffn_norm_enc = nullptr, *ffn_gate = nullptr, *ffn_down = nullptr,
                *ffn_up = nullptr, *ffn_gate_enc = nullptr, *ffn_down_enc = nullptr, *ffn_up_enc = nullptr,
                *ffn_gate_inp = nullptr, *ffn_gate_inp_s = nullptr, *ffn_gate_exps = nullptr,
                *ffn_down_exps = nullptr, *ffn_up_exps = nullptr, *ffn_gate_up_exps = nullptr,
                *ffn_gate_inp_b = nullptr, *ffn_gate_exps_b = nullptr, *ffn_down_exps_b = nullptr,
                *ffn_up_exps_b = nullptr, *ffn_gate_up_exps_b = nullptr, *ffn_latent_down = nullptr,
                *ffn_latent_up = nullptr, *ffn_pre_exp_norm = nullptr, *ffn_post_exp_norm = nullptr,
                *attn_resid_alpha = nullptr, *attn_resid_beta = nullptr, *ffn_resid_alpha = nullptr,
                *ffn_resid_beta = nullptr, *attn_vres_lambda = nullptr, *ffn_gate_inp_shexp = nullptr,
                *ffn_gate_shexp = nullptr, *ffn_down_shexp = nullptr, *ffn_up_shexp = nullptr,
                *ffn_gate_chexps = nullptr, *ffn_down_chexps = nullptr, *ffn_up_chexps = nullptr,
                *ffn_gate_b = nullptr, *ffn_down_b = nullptr, *ffn_up_b = nullptr, *ffn_act = nullptr,
                *ffn_exp_probs_b = nullptr, *ffn_exp_probs_b_vl = nullptr, *ffn_gate_tid2eid = nullptr,
                *dflash_attn_conv_base = nullptr, *dflash_attn_conv_proj = nullptr, *dflash_ffn_conv_base = nullptr,
                *dflash_ffn_conv_proj = nullptr, *dflash_ctx_mix = nullptr, *dflash_ctx_norm = nullptr,
                *dflash_wk_ctx = nullptr, *dflash_wv_ctx = nullptr, *dflash_attn_k_ctx_norm = nullptr,
                *lilicorr_attn_norm = nullptr, *lilicorr_mlp_norm = nullptr, *lilicorr_attn_in_proj = nullptr,
                *lilicorr_attn_in_proj_b = nullptr, *lilicorr_attn_out_proj = nullptr,
                *lilicorr_attn_out_proj_b = nullptr, *lilicorr_mlp_0 = nullptr, *lilicorr_mlp_0_b = nullptr,
                *lilicorr_mlp_2 = nullptr, *lilicorr_mlp_2_b = nullptr, *ssm_in = nullptr, *ssm_x = nullptr,
                *ssm_dt = nullptr, *ssm_out = nullptr, *ssm_conv1d = nullptr, *ssm_a = nullptr, *ssm_d = nullptr,
                *ssm_conv1d_b = nullptr, *ssm_dt_b = nullptr, *ssm_beta_alpha = nullptr, *ssm_alpha = nullptr,
                *time_mix_w1 = nullptr, *time_mix_w2 = nullptr, *time_mix_lerp_x = nullptr,
                *time_mix_lerp_w = nullptr, *time_mix_lerp_k = nullptr, *time_mix_lerp_v = nullptr,
                *time_mix_lerp_r = nullptr, *time_mix_lerp_g = nullptr, *time_mix_lerp_fused = nullptr,
                *time_mix_first = nullptr, *time_mix_decay = nullptr, *time_mix_decay_w1 = nullptr,
                *time_mix_decay_w2 = nullptr, *time_mix_key = nullptr, *time_mix_key_b = nullptr,
                *time_mix_value = nullptr, *time_mix_value_b = nullptr, *time_mix_receptance = nullptr,
                *time_mix_receptance_b = nullptr, *time_mix_gate = nullptr, *time_mix_w0 = nullptr,
                *time_mix_a0 = nullptr, *time_mix_a1 = nullptr, *time_mix_a2 = nullptr, *time_mix_v0 = nullptr,
                *time_mix_v1 = nullptr, *time_mix_v2 = nullptr, *time_mix_g1 = nullptr, *time_mix_g2 = nullptr,
                *time_mix_k_k = nullptr, *time_mix_k_a = nullptr, *time_mix_r_k = nullptr, *time_mix_ln = nullptr,
                *time_mix_ln_b = nullptr, *time_mix_output = nullptr, *channel_mix_lerp_k = nullptr,
                *channel_mix_lerp_r = nullptr, *channel_mix_key = nullptr, *channel_mix_receptance = nullptr,
                *channel_mix_value = nullptr, *rope_long = nullptr, *rope_short = nullptr, *rope_freqs = nullptr,
                *per_layer_inp_gate = nullptr, *per_layer_proj = nullptr, *per_layer_post_norm = nullptr,
                *altup_correct_coef = nullptr, *altup_correct_scale = nullptr, *altup_predict_coef = nullptr,
                *altup_router = nullptr, *altup_router_norm = nullptr, *laurel_l = nullptr, *laurel_r = nullptr,
                *laurel_post_norm = nullptr, *attn_sinks = nullptr, *attn_kv_norm = nullptr, *hc_attn_fn = nullptr,
                *hc_attn_base = nullptr, *hc_attn_scale = nullptr, *hc_ffn_fn = nullptr, *hc_ffn_base = nullptr,
                *hc_ffn_scale = nullptr, *attn_comp_wkv = nullptr, *attn_comp_wgate = nullptr,
                *attn_comp_ape = nullptr, *attn_comp_norm = nullptr, *indexer_comp_wkv = nullptr,
                *indexer_comp_wgate = nullptr, *indexer_comp_ape = nullptr, *indexer_comp_norm = nullptr,
                *visexp_attn_wqkv = nullptr, *visexp_attn_wo = nullptr, *visexp_ffn_gate = nullptr,
                *visexp_ffn_down = nullptr, *visexp_ffn_up = nullptr, *ffn_act_alpha_n = nullptr,
                *ffn_act_alpha_p = nullptr, *ffn_act_beta = nullptr, *ffn_act_eps = nullptr, *ssm_q_conv = nullptr,
                *ssm_k_conv = nullptr, *ssm_v_conv = nullptr, *ssm_f_a = nullptr, *ssm_f_b = nullptr,
                *ssm_beta = nullptr, *ssm_rda = nullptr, *ssm_g_a = nullptr, *ssm_g_b = nullptr,
                *ssm_o_norm = nullptr, *ssm_g = nullptr, *attn_res_score = nullptr, *ffn_res_score = nullptr,
                *ffn_routed_down = nullptr, *ffn_routed_up = nullptr, *ffn_routed_norm = nullptr,
                *indexer_k_norm = nullptr, *indexer_k_norm_b = nullptr, *indexer_proj = nullptr,
                *indexer_attn_k = nullptr, *indexer_attn_q_b = nullptr, *indexer_q_norm = nullptr,
                *indexer_q_norm_b = nullptr, *attn_ssmax_s = nullptr, *attn_ssmax_b = nullptr,
                *indexer_ssmax_s = nullptr, *indexer_ssmax_b = nullptr, *indexer_kpool_gate = nullptr,
                *indexer_kpool_ape = nullptr, *indexer_kpool_value = nullptr, *engram_kv = nullptr,
                *engram_gate = nullptr, *engram_kv_b = nullptr, *engram_lookup_norm = nullptr,
                *engram_pre_gamma = nullptr, *engram_hc_scale = nullptr, *index_q_proj = nullptr,
                *index_k_proj = nullptr, *index_q_norm = nullptr, *index_k_norm = nullptr, *hc_attn_norm = nullptr,
                *hc_attn_down = nullptr, *hc_attn_up = nullptr, *hc_attn_inject = nullptr, *hc_ffn_norm = nullptr,
                *hc_ffn_down = nullptr, *hc_ffn_up = nullptr, *hc_ffn_inject = nullptr,
                *hc_attn_down_inject = nullptr, *hc_ffn_down_inject = nullptr, *wqkv_z = nullptr,
                *ssm_beta_alpha_cat = nullptr, *ple_key = nullptr, *ple_value = nullptr, *ple_norm_key = nullptr,
                *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv1d = nullptr, *out_scale = nullptr,
                *hc_attn_mix = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_ffn_mix = nullptr,
                *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *attn_pass_lora_down = nullptr,
                *attn_pass_lora_up = nullptr, *attn_pass_gate = nullptr, *ffn_exp_embd = nullptr,
                *attn_ve_gate = nullptr, *attn_xsa_alpha = nullptr, *attn_resid_scale = nullptr,
                *attn_resid_scale_b = nullptr, *ffn_resid_scale = nullptr, *ffn_resid_scale_b = nullptr,
                *mudd_down = nullptr, *mudd_up = nullptr, *mudd_up_b = nullptr, *attn_rel = nullptr,
                *attn_rel_bias = nullptr, *attn_q_clip = nullptr, *attn_rel_clip = nullptr,
                *attn_sink_proj = nullptr, *attn_q_inp_norm = nullptr, *attn_k_inp_norm = nullptr,
                *attn_v_inp_norm = nullptr, *attn_k_conv = nullptr, *attn_v_conv = nullptr,
                *attn_k_conv_proj = nullptr, *attn_v_conv_proj = nullptr, *attn_post_conv = nullptr,
                *attn_res_query = nullptr, *ffn_post_conv = nullptr, *ffn_res_query = nullptr;

    llama_layer_posnet      posnet;
    llama_layer_convnext    convnext;
    llama_layer_shortconv   shortconv;
    llama_layer_zaya1       zaya1;
    llama_layer_nextn       nextn;
    llama_layer_switch_lora switch_lora;
};

struct llama_device {
    bool is_meta;
    ggml_backend_dev_t dev;
};

struct llama_meta_device_get_split_state_userdata {
    size_t                     n_devices;
    const struct llama_model * model;
};

// userdata is a llama_meta_device_get_split_state_userdata
struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata);

// Precisions recommended for the matmuls of a weight, keyed by the weight (src[0] of the op).
struct llama_prec_policy {
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_acc;  // accumulation
    std::unordered_map<const ggml_tensor *, ggml_prec> prec_src1; // activation

    // w defaults to res->src[0]; returns whether a precision was set on res
    bool apply(ggml_tensor * res, const ggml_tensor * w = nullptr) const;

    void set_acc(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_acc[w] = prec;
        }
    }

    void set_src1(const ggml_tensor * w, ggml_prec prec) {
        if (w) {
            prec_src1[w] = prec;
        }
    }

    ggml_prec get_src1(const ggml_tensor * w) const {
        const auto it = prec_src1.find(w);
        return it == prec_src1.end() ? GGML_PREC_UNDEFINED : it->second;
    }

    void load(llama_model_loader & ml, const llama_model & model);
};

// What the graph applies to the input of a matmul with a folded weight: the signs, then the block Hadamard rotation.
struct llama_hadamard_transform {
    ggml_tensor * rot;
    ggml_tensor * signs; // nullptr: no sign flip

    // perm_rep > 1: the input is first permuted from tiled head order [hd, nk, rep] to grouped order [hd, rep, nk]
    int64_t perm_hd  = 0;
    int64_t perm_nk  = 0;
    int64_t perm_rep = 0;

    // for ssm_out of a gated delta net, folded in grouped order of its n_v value heads; false if n_in does not fit them
    bool set_gdn_v_perm(int64_t n_in, int64_t n_v, int64_t n_k) {
        if (n_k <= 0 || n_v <= 0 || n_v % n_k != 0 || n_in % n_v != 0) {
            return false;
        }
        perm_hd  = n_in / n_v;
        perm_nk  = n_k;
        perm_rep = n_v / n_k;
        return true;
    }
};
using llama_hadamard_rotations = std::unordered_map<const ggml_tensor *, llama_hadamard_transform>;

// the ".scale" and ".input_scale" tensors of the matmul weights, keyed by weight
struct llama_weight_scales {
    using scale_map = std::unordered_map<const ggml_tensor *, ggml_tensor *>;

    scale_map scale;
    scale_map input_scale;

    ggml_tensor * get(const ggml_tensor * w) const       { return find(scale, w); }
    ggml_tensor * get_input(const ggml_tensor * w) const { return find(input_scale, w); }

    // a view takes the scale of the weight it views, which then has to be a single value
    static ggml_tensor * find(const scale_map & scales, const ggml_tensor * w) {
        auto it = scales.find(w);
        if (it == scales.end() && w->view_src) {
            it = scales.find(w->view_src);
            GGML_ASSERT(it == scales.end() || ggml_nelements(it->second) == 1);
        }
        return it == scales.end() ? nullptr : it->second;
    }
};

struct llama_hadamard {
    // read from the prism.hadamard metadata with the hparams: weight name -> block size
    std::unordered_map<std::string, uint32_t> weight_blocks;
    std::unordered_map<std::string, uint32_t> inverse_blocks;

    std::map<uint32_t, std::vector<int32_t>> sign_data; // input width -> +1/-1 per input

    bool gdn_v_grouped = false;
    bool tied_output   = false;

    // made after the tensors are loaded
    llama_hadamard_rotations rot; // folded weight -> transform of its input
    llama_hadamard_rotations inv; // latent lookup table -> inverse transform of the rows read
};

struct llama_rope_params {
    int32_t n_rot      = 0; // 0: the layer has no RoPE
    int32_t n_offs     = 0; // first rotated dim of a cached K head
    int32_t type       = LLAMA_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    ggml_tensor * factors = nullptr;
    ggml_tensor * k_norm  = nullptr; // K norm weight applied after RoPE, which a K-shift has to undo
};

struct llama_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    std::string name = "n/a";

    llama_hparams hparams = {};
    llama_vocab   vocab;

    llama_prec_policy   prec_policy;
    llama_hadamard      hdmd;
    llama_weight_scales w_scales;

    bool attn_rot = true; // llama_model_set_attn_rot()

    std::vector<std::string> classifier_labels;
    std::vector<std::string> decision_labels;

    std::vector<int32_t>  engram_token_map;   // deepseek41: token id -> id of its normalized form
    std::vector<uint64_t> engram_multipliers; // hy_v4_flash: n_modules * ngram_size hash multipliers

    ggml_tensor *tok_embd = nullptr, *type_embd = nullptr, *pos_embd = nullptr, *tok_norm = nullptr,
                *tok_norm_b = nullptr, *output_norm = nullptr, *output_res_score = nullptr,
                *output_res_query = nullptr, *output_norm_b = nullptr, *output = nullptr, *output_b = nullptr,
                *output_norm_enc = nullptr, *nextn_proj_pre = nullptr, *nextn_proj_post = nullptr,
                *hrm_z_l_init = nullptr, *stream_embd = nullptr, *depth_mem_state_write = nullptr,
                *depth_mem_meta_write = nullptr, *depth_mem_entry_bias = nullptr, *depth_mem_query = nullptr,
                *depth_mem_query_b = nullptr, *depth_mem_key = nullptr, *depth_mem_key_b = nullptr,
                *depth_mem_value = nullptr, *depth_mem_value_b = nullptr, *depth_mem_out = nullptr,
                *depth_mem_out_b = nullptr, *depth_mem_route_state = nullptr, *depth_mem_route_retr = nullptr,
                *depth_mem_route_diff = nullptr, *depth_mem_route_hist = nullptr, *depth_mem_route_b = nullptr,
                *depth_mem_stream_gate = nullptr, *depth_mem_stream_gate_b = nullptr, *cont_hidden_state = nullptr,
                *cont_hidden_retr = nullptr, *cont_hidden_diff = nullptr, *cont_hidden_route = nullptr,
                *cont_hidden_b = nullptr, *cont_output = nullptr, *cont_output_b = nullptr, *hc_head_fn = nullptr,
                *hc_head_base = nullptr, *hc_head_scale = nullptr, *cls = nullptr, *cls_b = nullptr,
                *cls_out = nullptr, *cls_out_b = nullptr, *cls_norm = nullptr, *cls_norm_b = nullptr,
                *conv1d = nullptr, *conv1d_b = nullptr, *altup_proj = nullptr, *altup_unembd_proj = nullptr,
                *per_layer_tok_embd = nullptr, *per_layer_tok_embd_s = nullptr, *value_embd = nullptr,
                *hc_head_norm = nullptr, *hc_head_down = nullptr, *hc_head_up = nullptr,
                *per_layer_model_proj = nullptr, *per_layer_proj_norm = nullptr, *fc = nullptr, *d2t = nullptr,
                *dspark_markov_w1 = nullptr, *dspark_markov_w2 = nullptr, *dspark_conf_proj = nullptr,
                *dspark_conf_proj_b = nullptr, *dspark_joint_proj = nullptr, *dspark_joint_proj_b = nullptr,
                *dspark_mask_embd = nullptr, *dspark_markov_w2_b = nullptr, *dspark_markov_ctx_mix = nullptr,
                *dspark_markov_ctx_norm = nullptr, *res_scale_in = nullptr, *res_scale_in_b = nullptr,
                *dflash_selector_prev = nullptr, *dflash_selector_next = nullptr, *dflash_selector_hidden = nullptr,
                *lilicorr_token_proj = nullptr, *lilicorr_token_proj_b = nullptr,
                *lilicorr_pass_hidden_proj = nullptr, *lilicorr_pass_hidden_proj_b = nullptr,
                *lilicorr_feature_norm = nullptr, *lilicorr_feature_norm_b = nullptr,
                *lilicorr_feature_mlp_1 = nullptr, *lilicorr_feature_mlp_1_b = nullptr,
                *lilicorr_feature_mlp_3 = nullptr, *lilicorr_feature_mlp_3_b = nullptr,
                *lilicorr_slot_embedding = nullptr, *lilicorr_rank_embedding = nullptr,
                *lilicorr_attention_bias = nullptr, *lilicorr_context_proj = nullptr,
                *lilicorr_context_proj_b = nullptr, *lilicorr_output_norm = nullptr, *lilicorr_anchor_norm = nullptr,
                *lilicorr_factor_input_proj = nullptr, *lilicorr_factor_input_proj_b = nullptr,
                *lilicorr_out_head = nullptr, *lilicorr_out_head_b = nullptr, *lilicorr_in_head = nullptr,
                *lilicorr_in_head_b = nullptr, *lilicorr_anchor_out_head = nullptr,
                *lilicorr_anchor_out_head_b = nullptr, *dense_2_out_layers = nullptr,
                *dense_2_out_layers_b = nullptr, *dense_3_out_layers = nullptr;

    float per_layer_tok_embd_scale = 1.0f; // value of per_layer_tok_embd_s, read after load

    std::vector<int32_t> target_layer_ids; // eagle3, dflash: layers of the target model that are extracted

    std::vector<llama_layer> layers;

    std::unordered_map<std::string, std::string> gguf_kv; // every metadata value that is no array, as text

    std::unordered_map<std::string, std::vector<std::string>> gguf_kv_arr; // llama_model_meta_arr_str()

    std::vector<llama_device> devices;

    std::vector<std::pair<std::string, struct ggml_tensor *>> tensors_by_name;

    std::unordered_set<llama_adapter_lora *> loras; // owned

    std::unordered_set<const ggml_tensor *> can_prefetch; // lazily read tensors

    llama_meta_device_get_split_state_userdata get_split_state_ud;

    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit llama_model(const llama_model_params & params);
    virtual ~llama_model();

    std::string arch_name() const;
    std::string type_name() const;

    std::string desc() const;

    llama_ftype ftype() const;

    size_t size() const; // bytes of the tensors in the file
    size_t n_tensors() const;
    size_t n_devices() const;
    const float * tensor_split() const;

    uint32_t n_gpu_layers() const; // counts the output layer
    llama_split_mode split_mode() const;
    bool no_alloc() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    uint64_t n_elements() const;

    void print_info() const;

    ggml_backend_dev_t dev_layer(int il) const;
    ggml_backend_dev_t dev_output() const;

    ggml_backend_buffer_type_t select_buft(int il) const;

    bool has_tensor_overrides() const;

    const struct ggml_tensor * get_tensor(const char * name) const;

    // used by the graph of the model and by the K-shift of its cache
    virtual llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const;

    // same, for the keys of the lightning indexer
    virtual llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const;

    float get_rope_freq_base (const llama_cparams & cparams, int il) const;
    float get_rope_freq_scale(const llama_cparams & cparams, int il) const;

    ggml_tensor * get_rope_factors(const llama_cparams & cparams, int il) const;

    // nullptr for a model that keeps nothing between batches
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const;

    // the graph of a context is sized for this many nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    // whether the keys of the lightning indexer get the Hadamard transform
    virtual bool lid_k_hdmd() const { return false; }

    ggml_cgraph * build_graph(const llm_graph_params & params) const;

    virtual void load_stats  (llama_model_loader & ml) = 0;
    virtual void load_hparams(llama_model_loader & ml) = 0;
    virtual void load_vocab  (llama_model_loader & ml) = 0;
    virtual bool load_tensors(llama_model_loader & ml) = 0; // false: cancelled by the progress callback

    virtual void load_arch_hparams(llama_model_loader & ml) = 0;
    virtual void load_arch_tensors(llama_model_loader & ml) = 0;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

    // runs after the tensors and their scales are created
    virtual void post_arch_tensors(llama_model_loader &) {}

protected:
    llama_model_params params;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params);
llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params);

// Base class of the model definitions.
struct llama_model_base : public llama_model {
    friend struct llama_model;

    llama_model * model;
    llama_model_loader * ml = nullptr; // set while load_tensors() runs
    const LLM_TN tn;

    // the flags of llama_model_loader, which is not defined here
    const int TENSOR_DUPLICATED;
    const int TENSOR_NOT_REQUIRED;
    const int TENSOR_SKIP;
    const int TENSOR_SKIP_IF_VIRTUAL;
    const int TENSOR_ALLOW_RESHAPE;
    const int TENSOR_READ_LAZY;
    const int TENSOR_NO_SCALE;

    explicit llama_model_base(const llama_model_params & params);
    virtual ~llama_model_base() = default;

    // also creates the ".scale" and ".input_scale" tensors of a matmul weight
    ggml_tensor * create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);
    ggml_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // the merged gate_up_exps if the file has it, else gate_exps and up_exps
    void create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags);

    // the merged qkv if the file has it, else q, k and v
    void create_tensor_qkv(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_, int flags);

    // tensor flags for a file that holds the trunk, the NextN layers, or both
    struct nextn_flags_t {
        int trunk; // TENSOR_NOT_REQUIRED if the file holds only the NextN layers
        int mtp;   // TENSOR_NOT_REQUIRED if it holds only the trunk, TENSOR_SKIP if MTP is not loaded
    };
    nextn_flags_t nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe = LLM_TENSOR_ATTN_NORM) const;

    void load_hparams_hadamard(llama_model_loader & ml);
    void load_tensors_hadamard();

    // the SWA pattern is one flag per layer, or a period that set_swa_pattern() expands
    void load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first = false);

    void load_stats  (llama_model_loader & ml) override;
    void load_hparams(llama_model_loader & ml) override;
    void load_vocab  (llama_model_loader & ml) override;
    bool load_tensors(llama_model_loader & ml) override;
    void load_prec_policy(llama_model_loader & ml);

    void load_arch_hparams(llama_model_loader & ml) override = 0;
    void load_arch_tensors(llama_model_loader & ml) override = 0;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override = 0;
};

// Locals for load_arch_tensors(); the sizes are int64_t because they are used as tensor dimensions.
#define LLAMA_LOAD_LOCAL(type, name, value) const type name = value; GGML_UNUSED(name);
#define LLAMA_LOAD_LOCALS \
    LLAMA_LOAD_LOCAL(int,     n_layer,       hparams.n_layer()) \
    LLAMA_LOAD_LOCAL(int,     n_layer_all,   hparams.n_layer_all) \
    LLAMA_LOAD_LOCAL(int,     n_layer_nextn, hparams.n_layer_nextn) \
    LLAMA_LOAD_LOCAL(int64_t, n_head,        hparams.n_head()) \
    LLAMA_LOAD_LOCAL(int64_t, n_head_kv,     hparams.n_head_kv()) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd,        hparams.n_embd) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd_k_gqa,  hparams.n_embd_k_gqa()) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd_v_gqa,  hparams.n_embd_v_gqa()) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd_head_k, hparams.n_embd_head_k()) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd_head_v, hparams.n_embd_head_v()) \
    LLAMA_LOAD_LOCAL(int64_t, n_ff,          hparams.n_ff()) \
    LLAMA_LOAD_LOCAL(int64_t, n_embd_gqa,    n_embd_v_gqa) \
    LLAMA_LOAD_LOCAL(int64_t, n_vocab,       vocab.n_tokens()) \
    LLAMA_LOAD_LOCAL(int64_t, n_token_types, vocab.n_token_types()) \
    LLAMA_LOAD_LOCAL(int64_t, n_rot,         hparams.n_rot()) \
    LLAMA_LOAD_LOCAL(int64_t, n_expert,      hparams.n_expert) \
    LLAMA_LOAD_LOCAL(int64_t, n_expert_used, hparams.n_expert_used()) \
    LLAMA_LOAD_LOCAL(int64_t, n_ctx_train,   hparams.n_ctx_train)

// for the tests
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
