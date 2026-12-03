#include "llama-hparams.h"

#include "ggml.h"

#include <algorithm>

#define CHECK_LAYER(il) \
    if ((il) >= n_layer_all) GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all)

#define CHECK_LAYER_FATAL(il) \
    if ((il) >= n_layer_all) GGML_ABORT("fatal error")

static void set_pattern(llama_hparams::per_layer<uint32_t> & flags, const llama_hparams & hp, uint32_t n_pattern, bool dense_first) {
    const uint32_t dense = dense_first ? 0 : n_pattern - 1;
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        flags[il] = il < hp.n_layer() && (n_pattern == 0 || il % n_pattern != dense);
    }
}

using layer_getter = uint32_t (llama_hparams::*)(uint32_t) const;

// both read layer 0 first, so they abort for a model without layers
static bool varies(const llama_hparams & hp, layer_getter get) {
    const uint32_t first = (hp.*get)(0);
    for (uint32_t il = 1; il < hp.n_layer_all; ++il) {
        if ((hp.*get)(il) != first) {
            return true;
        }
    }
    return false;
}

static uint32_t max_of(const llama_hparams & hp, layer_getter get) {
    uint32_t val = (hp.*get)(0);
    for (uint32_t il = 1; il < hp.n_layer_all; ++il) {
        val = std::max(val, (hp.*get)(il));
    }
    return val;
}

void llama_hparams::set_swa_pattern(uint32_t n_pattern, bool dense_first) {
    set_pattern(is_swa_impl, *this, n_pattern, dense_first);
}

void llama_hparams::set_recr_pattern(uint32_t n_pattern, bool dense_first) {
    set_pattern(is_recr_impl, *this, n_pattern, dense_first);
}

bool llama_hparams::is_swa_any() const {
    return std::any_of(is_swa_impl.begin(), is_swa_impl.begin() + n_layer_all, [](uint32_t v) { return v != 0; });
}

uint32_t llama_hparams::n_head(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return n_head_arr[il];
}

uint32_t llama_hparams::n_head_kv(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return n_head_kv_arr[il];
}

uint32_t llama_hparams::n_ff(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return n_ff_arr[il];
}

uint32_t llama_hparams::n_ff_exp(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return n_ff_exp_arr[il];
}

uint32_t llama_hparams::n_expert_used(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return n_expert_used_arr[il];
}

uint32_t llama_hparams::n_expert_used_max() const {
    return n_layer_all == 0 ? 0 : *std::max_element(n_expert_used_arr.begin(), n_expert_used_arr.begin() + n_layer_all);
}

uint32_t llama_hparams::n_gqa(uint32_t il) const {
    const uint32_t heads = n_head(il), heads_kv = n_head_kv(il);
    return heads_kv == 0 ? 0 : heads / heads_kv;
}

uint32_t llama_hparams::n_rot(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return is_swa_impl[il] ? n_rot_swa : n_rot_full;
}

uint32_t llama_hparams::n_embd_inp() const {
    return n_embd_inp_impl > 0 ? n_embd_inp_impl : n_embd * (1 + n_deepstack_layers);
}

uint32_t llama_hparams::n_embd_inp_enc() const {
    return n_embd_inp_enc_impl > 0 ? n_embd_inp_enc_impl : n_embd_inp();
}

uint32_t llama_hparams::n_embd_out() const {
    return n_embd_out_impl > 0 ? n_embd_out_impl : n_embd;
}

uint32_t llama_hparams::n_embd_head_k(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return is_swa_impl[il] ? n_embd_head_k_swa : n_embd_head_k_full;
}

uint32_t llama_hparams::n_embd_head_v(uint32_t il) const {
    CHECK_LAYER_FATAL(il);
    return is_swa_impl[il] ? n_embd_head_v_swa : n_embd_head_v_full;
}

uint32_t llama_hparams::n_embd_k_gqa(uint32_t il) const {
    return n_embd_head_k(il) * n_head_kv(il);
}

uint32_t llama_hparams::n_embd_v_gqa(uint32_t il) const {
    return n_embd_head_v(il) * n_head_kv(il);
}

bool llama_hparams::is_n_embd_k_gqa_variable() const {
    return varies(*this, &llama_hparams::n_embd_k_gqa);
}

bool llama_hparams::is_n_embd_v_gqa_variable() const {
    return varies(*this, &llama_hparams::n_embd_v_gqa);
}

uint32_t llama_hparams::n_embd_k_gqa_max() const {
    return max_of(*this, &llama_hparams::n_embd_k_gqa);
}

uint32_t llama_hparams::n_embd_v_gqa_max() const {
    return max_of(*this, &llama_hparams::n_embd_v_gqa);
}

uint32_t llama_hparams::n_embd_r() const {
    const uint32_t n_hist = ssm_d_conv > 0 ? ssm_d_conv - 1 : 0; // conv columns kept, the oldest one is shifted out
    return wkv_head_size       ? token_shift_count * n_embd                             // RWKV token shift
         : n_sconv_channels    ? n_sconv_channels * (n_shortconv_l_cache - 1)           // Inkling2, sets l_cache too
         : n_shortconv_l_cache ? n_embd * (n_shortconv_l_cache - 1)                     // LFM2
         : n_cca_qk            ? 2 * (ssm_d_conv - 1) * n_cca_qk                        // ZAYA1: two convolutions
         : n_embd_head_kda     ? 3 * (ssm_d_conv > 0 ? n_hist : 3) * n_head() * n_embd_head_kda // Kimi KDA: Q, K, V
         :                       n_hist * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state);       // Mamba
}

uint32_t llama_hparams::n_embd_s() const {
    // Kimi KDA and MiniMax linear attention keep [head_dim, head_dim, n_head]
    const uint32_t head_dim = n_embd_head_kda ? n_embd_head_kda : n_embd_head_la;
    return wkv_head_size ? n_embd * wkv_head_size
         : n_cca_qk      ? n_embd_v_gqa() / 2 // ZAYA1: delayed value of the previous token
         : head_dim      ? head_dim * head_dim * n_head()
         :                 ssm_d_state * ssm_d_inner;
}

bool llama_hparams::is_recr(uint32_t il) const {
    CHECK_LAYER(il);
    return is_recr_impl[il];
}

uint32_t llama_hparams::ple_conv_state() const {
    if (ple_n_heads == 0 || ple_conv_kernel == 0) {
        return 0;
    }
    // the convolution is dilated by the n-gram size
    return (ple_conv_kernel - 1) * ple_ngram_size * dsv4_hc_mult * n_embd;
}

bool llama_hparams::is_ple(uint32_t il) const {
    CHECK_LAYER(il);
    return is_ple_impl[il];
}

uint32_t llama_hparams::n_pos_per_embd() const {
    return rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

bool llama_hparams::is_swa(uint32_t il) const {
    CHECK_LAYER(il);
    return is_swa_impl[il];
}

bool llama_hparams::is_mla() const {
    assert((n_embd_head_k_mla_impl == 0) == (n_embd_head_v_mla_impl == 0));
    return n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0;
}

bool llama_hparams::is_indexer_full(uint32_t il) const {
    if (il >= n_layer()) {
        GGML_ABORT("%s: il (%u) out of bounds (n_layer: %u)\n", __func__, il, n_layer());
    }
    return is_indexer_full_impl[il];
}

uint32_t llama_hparams::n_embd_head_k_mla() const {
    return is_mla() ? n_embd_head_k_mla_impl : n_embd_head_k();
}

uint32_t llama_hparams::n_embd_head_v_mla() const {
    return is_mla() ? n_embd_head_v_mla_impl : n_embd_head_v();
}

bool llama_hparams::has_kv(uint32_t il) const {
    return kv_source(il) == il;
}

uint32_t llama_hparams::kv_source(uint32_t il) const {
    CHECK_LAYER(il);
    return kv_source_impl[il];
}

bool llama_hparams::has_rope(uint32_t il) const {
    // the router layer holds routing signal, not positions
    if (router_layer >= 0 && (int32_t) il == router_layer) {
        return false;
    }
    CHECK_LAYER(il);
    return rope_pattern[il] != 0;
}

uint32_t llama_hparams::n_layer() const {
    return n_layer_all - n_layer_nextn;
}

bool llama_hparams::use_mrope() const {
    return rope_sections[0] > 0 && rope_sections[1] > 0;
}
