#include "llama-graph.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>

//
// helpers
//

// an input that no node of the allocated graph reads has no buffer
static bool has_buffer(const ggml_tensor * t) {
    return t && t->buffer;
}

static ggml_tensor * new_input(ggml_context * ctx, ggml_type type, std::initializer_list<int64_t> ne, const char * name = nullptr) {
    ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.begin());
    ggml_set_input(t);
    if (name) {
        ggml_set_name(t, name);
    }
    return t;
}

template <typename T>
static void set_data(ggml_tensor * t, const T * data, size_t n_elements) {
    ggml_backend_tensor_set(t, data, 0, n_elements*ggml_element_size(t));
}

static int64_t n_streams(const llama_ubatch & ubatch, const llama_cparams & cparams) {
    return cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
}

static ggml_tensor * new_kq_mask(ggml_context * ctx, ggml_type type, int64_t n_kv, int64_t n_tokens, int64_t n_stream) {
    return new_input(ctx, type, { n_kv, n_tokens/n_stream, 1, n_stream }, "attn_inp_kq_mask");
}

// mask over the whole cache; flash attention and the lightning indexer (force_f16) need F16
static ggml_tensor * new_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false) {
    return new_kq_mask(ctx, cparams.flash_attn || force_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32,
            mctx->get_n_kv(), ubatch.n_tokens, n_streams(ubatch, cparams));
}

static bool kq_mask_fits(const ggml_tensor * t, int64_t n_kv, int64_t n_tokens, int64_t n_stream) {
    return t->ne[0] == n_kv && t->ne[1] == n_tokens/n_stream && t->ne[2] == 1 && t->ne[3] == n_stream;
}

static bool can_reuse_kq_mask(
        const ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    return kq_mask_fits(kq_mask, mctx->get_n_kv(), ubatch.n_tokens, n_streams(ubatch, cparams));
}

// mask over the cell rows of each sequence when the cache gives rows, over the whole cache otherwise
static llm_attn_mask new_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask mask;

    mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        mask.raw = new_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        mask.rows = new_input(ctx, GGML_TYPE_I32, { n_kv_rows, n_slices }, "attn_inp_kv_rows");
        mask.raw  = new_kq_mask(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens, n_slices);
    }

    return mask;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);

    // rows need the ubatch to split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    if (use_rows != (mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(mask.raw, mctx, ubatch, cparams);
    }

    return mask.n_kv == mctx->get_n_kv() &&
           mask.rows->ne[0] == n_kv_rows &&
           mask.rows->ne[1] == n_slices &&
           kq_mask_fits(mask.raw, n_kv_rows, ubatch.n_tokens, n_slices);
}

// fills the idxs and the mask that were built for one cache
static void set_cache_inputs(
        const llama_kv_cache_context * mctx,
        ggml_tensor * k_idxs,
        ggml_tensor * v_idxs,
        const llm_attn_mask & mask,
        const llama_ubatch * ubatch,
        bool causal_attn) {
    if (has_buffer(k_idxs)) {
        mctx->set_input_k_idxs(k_idxs, ubatch);
    }
    if (has_buffer(v_idxs)) {
        mctx->set_input_v_idxs(v_idxs, ubatch);
    }
    if (has_buffer(mask.raw) || has_buffer(mask.rows)) {
        mctx->set_input_attn_mask(mask, ubatch, causal_attn);
    }
}

// whether the idxs and the mask that were built for one cache fit params
// k_alloc, mask_alloc: a tensor without a buffer fits anything
// dense: the mask never has rows
static bool can_reuse_cache(
        const ggml_tensor * k_idxs,
        const llm_attn_mask & mask,
        const llama_kv_cache_context * mctx,
        const llm_graph_params & params,
        bool k_alloc    = false,
        bool mask_alloc = false,
        bool dense      = false) {
    if ((!k_alloc || has_buffer(k_idxs)) && k_idxs->ne[0] != params.ubatch.n_tokens) {
        return false;
    }
    if (mask_alloc && !has_buffer(mask.raw)) {
        return true;
    }
    return dense ?
        can_reuse_kq_mask  (mask.raw, mctx, params.ubatch, params.cparams) :
        can_reuse_attn_mask(mask,     mctx, params.ubatch, params.cparams);
}

static void set_attn_inputs(const llm_graph_input_attn_kv & inp, const llama_kv_cache_context * mctx, const llama_ubatch * ubatch, bool causal_attn) {
    set_cache_inputs(mctx, inp.self_k_idxs, inp.self_v_idxs, inp.self_attn_mask, ubatch, causal_attn);
}

static void set_attn_inputs(const llm_graph_input_attn_k & inp, const llama_kv_cache_context * mctx, const llama_ubatch * ubatch, bool causal_attn) {
    set_cache_inputs(mctx, inp.self_k_idxs, nullptr, inp.self_attn_mask, ubatch, causal_attn);
}

static void set_attn_inputs(const llm_graph_input_attn_kv_iswa & inp, const llama_kv_cache_iswa_context * mctx, const llama_ubatch * ubatch, bool causal_attn) {
    set_cache_inputs(mctx->get_base(), inp.self_k_idxs,     inp.self_v_idxs,     inp.self_attn_mask,     ubatch, causal_attn);
    set_cache_inputs(mctx->get_swa(),  inp.self_k_idxs_swa, inp.self_v_idxs_swa, inp.self_attn_mask_swa, ubatch, causal_attn);
}

template <typename inp_t>
static bool can_reuse_attn(const inp_t & inp, const llama_kv_cache_context * mctx, const llm_graph_params & params) {
    return can_reuse_cache(inp.self_k_idxs, inp.self_attn_mask, mctx, params);
}

// the idxs of a cache without layers are not allocated
template <typename inp_t>
static bool can_reuse_attn(
        const inp_t & inp,
        const llama_kv_cache_iswa_context * mctx,
        const llm_graph_params & params,
        bool mask_alloc = false,
        bool dense      = false) {
    return can_reuse_cache(inp.self_k_idxs,     inp.self_attn_mask,     mctx->get_base(), params, true, mask_alloc, dense) &&
           can_reuse_cache(inp.self_k_idxs_swa, inp.self_attn_mask_swa, mctx->get_swa(),  params, true, mask_alloc, dense);
}

static void set_rs_inputs(llm_graph_input_rs & inp, const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (inp.s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp.s_copy->buffer));
        int32_t * data = (int32_t *) inp.s_copy->data;

        // the copy destinations are the cells between head and head + n_rs
        const uint32_t n_rs = mctx->get_n_rs();
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    inp.set_input_rep(mctx, ubatch);
}

static bool can_reuse_rs(const llm_graph_input_rs & inp, const llama_memory_recurrent_context * mctx, const llama_ubatch & ubatch) {
    return inp.s_copy->ne[0]      == mctx->get_n_rs()  &&
           inp.s_copy_main->ne[0] == ubatch.n_seqs     &&
           inp.head               == mctx->get_head()  &&
           inp.rs_z               == mctx->get_rs_z()  &&
           inp.rs_in_place        == mctx->get_rs_in_place();
}

// token rows of the mixed path; a ubatch that is not mixed is sized for the worst case
static int64_t n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    return std::count(ubatch.type, ubatch.type + ubatch.n_tokens, 0);
}

//
// graph inputs
//

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;
    const bool    mixed    = ubatch->is_mixed();

    if (ubatch->token) {
        set_data(tokens, ubatch->token, n_tokens);
    }

    if (ubatch->embd_row && embd_rows) {
        set_data(embd_rows, ubatch->embd_row, n_tokens);
    }

    if (ubatch->embd && embd && !mixed) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        set_data(embd, ubatch->embd, n_tokens*n_embd);
    }

    if (mixed && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (int64_t i = 0; i < n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),   0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(), 0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd, 0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        std::vector<float> scale(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (mixed && ubatch->type[i]);
            scale[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, scale.data(), 0, ggml_nbytes(scale_rows));
    }
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    const auto & ub = params.ubatch;

    return (!ub.token    || (tokens    && tokens->ne[0]    == ub.n_tokens)) &&
           (!ub.embd     || (embd      && embd->ne[1]      == ub.n_tokens)) &&
           (!ub.embd_row || (embd_rows && embd_rows->ne[0] == ub.n_tokens)) &&
           (!mixed_tokens || mixed_tokens->ne[0] == n_tok_rows(ub)) &&
           (!mixed_embd   || mixed_embd->ne[1]   == ub.n_tokens)    &&
           (!scale_rows   || scale_rows->ne[1]   == ub.n_tokens);
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        set_data(tokens, ubatch->token, n_tokens);
    } else {
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        set_data(embd, ubatch->embd, n_tokens*n_embd);
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        set_data(h_rows, ubatch->data->embd_state_row.data(), n_tokens);
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    set_data(h, ubatch->embd_state, n_tokens*n_embd_state);
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    const auto & ub = params.ubatch;

    const bool has_rows = ub.data && !ub.data->embd_state_row.empty();

    return (!ub.token      || (tokens && tokens->ne[0] == ub.n_tokens)) &&
           (!ub.embd       || (embd   && embd->ne[1]   == ub.n_tokens)) &&
           (!ub.embd_state || (h      && h->ne[1]      == ub.n_tokens)) &&
           has_rows == (h_rows != nullptr) &&
           (!has_rows || h_rows->ne[0] == ub.n_tokens);
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const size_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    std::copy_n(ubatch->data->batch_idxs.begin(), n_tokens, (int64_t *) idxs->data);
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (!ubatch->pos || !pos) {
        return;
    }

    const int64_t n_tokens = ubatch->n_tokens;
    const bool    mixed    = ubatch->is_mixed();

    if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || (!mixed && ubatch->token)) {
        set_data(pos, ubatch->pos, n_tokens*n_pos_per_embd);
        return;
    }

    // the batch gives [t, y, x, z] for an embd row and [p, p, p, 0] for a token row; only embd rows are reordered
    GGML_ASSERT(n_pos_per_embd == 4);

    if (rope_section_order != LLAMA_ROPE_SECTION_ORDER_ZYXT) {
        GGML_ABORT("unsupported rope section order");
    }
    static const int64_t zyxt[4] = { 3, 1, 2, 0 };

    std::vector<llama_pos> data(4*n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        const bool is_embd = !mixed || ubatch->type[i];
        for (int64_t s = 0; s < 4; ++s) {
            data[s*n_tokens + i] = ubatch->pos[(is_embd ? zyxt[s] : s)*n_tokens + i];
        }
    }
    set_data(pos, data.data(), data.size());
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    return pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (!ubatch->pos || !attn_scale) {
        return;
    }

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(f_attn_temp_scale != 0.0f);
    GGML_ASSERT(n_attn_temp_floor_scale != 0);

    std::vector<float> data(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        if (attn_temp_pow) {
            // (1 + (pos + offset) / floor_scale) ^ scale
            const double p = ubatch->pos[i];
            data[i] = (float) std::exp((double) f_attn_temp_scale * std::log1p((p + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
        } else {
            const float p = ubatch->pos[i];
            data[i] = std::log(std::floor((p + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0) * f_attn_temp_scale + 1.0;
        }
    }

    set_data(attn_scale, data.data(), n_tokens);
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // the log form never reuses
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (!pos_bucket) {
        return;
    }

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
    GGML_ASSERT(!ubatch->equal_seqs());

    int32_t * data = (int32_t *) pos_bucket->data;

    for (int64_t j = 0; j < n_tokens; ++j) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        std::iota(data, data + n_tokens, 0);
        return;
    }

    GGML_ASSERT(ubatch->output);

    for (int64_t i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            *data++ = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    return n_outputs == params.n_outputs;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seeded by the position: other ids on each step, the same ones when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    return ids->ne[1] == params.ubatch.n_tokens;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (!cparams.embeddings ||
        (cparams.pooling_type != LLAMA_POOLING_TYPE_MEAN &&
         cparams.pooling_type != LLAMA_POOLING_TYPE_RANK)) {
        return;
    }

    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seq_tokens = ubatch->n_seq_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    GGML_ASSERT(mean);
    GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

    float * data = (float *) mean->data;
    std::fill_n(data, n_tokens*n_seqs_unq, 0.0f);

    // calls f(seq_idx, i) for every sequence of every sequence set, i being the first token of the set
    const auto each_seq = [&](const auto & f) {
        for (int64_t i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                f(ubatch->seq_idx[ubatch->seq_id[i][s]], i);
            }
        }
    };

    std::vector<uint64_t> sums(n_seqs_unq, 0);
    each_seq([&](int32_t seq_idx, int64_t) {
        sums[seq_idx] += n_seq_tokens;
    });

    each_seq([&](int32_t seq_idx, int64_t i) {
        const float div = sums[seq_idx] > 0 ? 1.0f/float(sums[seq_idx]) : 0.0f;
        std::fill_n(data + seq_idx*n_tokens + i, n_seq_tokens, div);
    });
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const auto pooling = cparams.pooling_type;

    if (!cparams.embeddings ||
        (pooling != LLAMA_POOLING_TYPE_CLS  &&
         pooling != LLAMA_POOLING_TYPE_RANK &&
         pooling != LLAMA_POOLING_TYPE_LAST)) {
        return;
    }

    const int64_t n_tokens   = ubatch->n_tokens;
    const int64_t n_seqs_unq = ubatch->n_seqs_unq;

    GGML_ASSERT(cls);
    GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

    uint32_t * data = (uint32_t *) cls->data;
    std::fill_n(data, n_seqs_unq, 0);

    // the row of the last position of each sequence, or of the first one
    const bool last = pooling == LLAMA_POOLING_TYPE_LAST || (pooling == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn);

    std::vector<int> target_pos(n_seqs_unq, -1);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_pos pos = ubatch->pos[i];

        for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
            const int32_t seq_idx = ubatch->seq_idx[ubatch->seq_id[i][s]];
            int & target = target_pos[seq_idx];

            if (target == -1 || (last ? pos >= target : pos < target)) {
                target        = pos;
                data[seq_idx] = i;
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    set_rs_inputs(*this, mctx, ubatch);
}

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (!has_rep) {
        return;
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(rep_n->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols->buffer));

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    for (int64_t s = 0; s < ubatch->n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        reps[s] = n_rep;

        // the conv history is [window | pending]: the window starts after the kept tokens
        std::iota(cols + s*n_conv, cols + (s + 1)*n_conv, (int32_t) n_rep);
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    return can_reuse_rs(*this, mctx, params.ubatch);
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);

    const char * swa_type_str =
        swa_type == LLAMA_SWA_TYPE_NONE      ? "LLAMA_SWA_TYPE_NONE"      :
        swa_type == LLAMA_SWA_TYPE_STANDARD  ? "LLAMA_SWA_TYPE_STANDARD"  :
        swa_type == LLAMA_SWA_TYPE_CHUNKED   ? "LLAMA_SWA_TYPE_CHUNKED"   :
        swa_type == LLAMA_SWA_TYPE_SYMMETRIC ? "LLAMA_SWA_TYPE_SYMMETRIC" : "unknown";

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    const int n_cols = std::min<int64_t>(20, n_kv);
    const int n_rows = std::min<int64_t>(20, n_tokens);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < n_cols; ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < n_rows; ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < n_cols; ++j) {
            LLAMA_LOG_DEBUG("%s", llama_cast<float>(data[i*n_kv + j]) == -INFINITY ? " ∞" : " 0");
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

// calls f with the host data of an F16 or F32 mask in its own type
template <typename fn_t>
static void with_mask_data(ggml_tensor * mask, fn_t && f) {
    GGML_ASSERT(mask);
    GGML_ASSERT(ggml_backend_buffer_is_host(mask->buffer));

    if (mask->type == GGML_TYPE_F16) {
        f((ggml_fp16_t *) mask->data);
    } else {
        f((float *) mask->data);
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    // group: the decision group of each token, see llama_batch_ext_set_decision_group()
    const auto fill = [&](ggml_tensor * mask, uint32_t n_swa, llama_swa_type swa_type, bool causal, const int32_t * group) {
        with_mask_data(mask, [&](auto * data) {
            using T = std::remove_reference_t<decltype(*data)>;
            std::fill_n(data, ggml_nelements(mask), llama_cast<T>(-INFINITY));

            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                const llama_seq_id s1 = ubatch->seq_id[i1][0];
                const llama_pos    p1 = ubatch->pos[i1];
                const int32_t      g1 = group ? group[i1] : 0;

                for (int64_t i0 = 0; i0 < n_tokens; ++i0) {
                    const llama_pos p0 = ubatch->pos[i0];
                    const int32_t   g0 = group ? group[i0] : 0;

                    const bool masked =
                        ubatch->seq_id[i0][0] != s1 ||           // another sequence
                        (g0 != 0 && g1 != 0 && g0 != g1) ||      // another question
                        (causal && p0 > p1) ||                   // the future
                        llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1);

                    if (!masked) {
                        const float f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                        data[i1*n_kv + i0] = llama_cast<T>(f);
                    }
                }
            }

            if (debug) {
                print_mask(data, n_tokens, n_kv, n_swa, swa_type);
            }
        });
    };

    fill(self_attn_mask.raw, 0, LLAMA_SWA_TYPE_NONE, cparams.causal_attn, ubatch->decision_group);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        // see llama_non_causal_type
        const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

        fill(self_attn_mask_swa.raw, hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    set_attn_inputs(*this, mctx, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_attn(*this, mctx, params);
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    set_attn_inputs(*this, mctx, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    return can_reuse_attn(*this, mctx, params);
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the K/V input is the one of the base cache
    mctx = mctx_msa->get_base();

    return (!self_k_idxs_idx || self_k_idxs_idx->ne[0] == params.ubatch.n_tokens) && can_reuse_attn(*this, mctx, params);
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    // the MLA mask has no buffer when the top-k layers use the indexer mask
    set_cache_inputs(mctx->get_mla(), self_k_idxs_mla, nullptr, self_attn_mask_mla, ubatch, cparams.causal_attn);
    set_cache_inputs(mctx->get_lid(), self_k_idxs_lid, nullptr, self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    return can_reuse_cache(self_k_idxs_mla, self_attn_mask_mla, mctx->get_mla(), params) &&
           can_reuse_cache(self_k_idxs_lid, self_attn_mask_lid, mctx->get_lid(), params);
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    return inp_dsa->can_reuse_impl(params) && inp_swa->can_reuse_impl(params);
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    set_attn_inputs(*this, mctx, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    return can_reuse_attn(*this, mctx, params, true);
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    set_cache_inputs(mctx->get_base(), self_k_idxs,     nullptr, self_attn_mask,     ubatch, cparams.causal_attn);
    set_cache_inputs(mctx->get_swa(),  self_k_idxs_swa, nullptr, self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    return can_reuse_attn(*this, mctx, params, true);
}

//
// DSV4 inputs
//

using dsv4_comp_plan = llama_kv_cache_dsv4_context::comp_plan;

// calls f(input tensor, plan vector, name) for each state input of a compressed cache
template <typename inp_t, typename fn_t>
static void dsv4_each_state_input(inp_t & inp, const dsv4_comp_plan & plan, fn_t && f) {
    f(inp.state_pos,               plan.state_pos,               "state_pos");
    f(inp.state_persist_src_idxs,  plan.state_persist_src_idxs,  "state_persist_src_idxs");
    f(inp.state_persist_dst_idxs,  plan.state_persist_dst_idxs,  "state_persist_dst_idxs");
    f(inp.state_restore_src_idxs,  plan.state_restore_src_idxs,  "state_restore_src_idxs");
    f(inp.state_restore_dst_idxs,  plan.state_restore_dst_idxs,  "state_restore_dst_idxs");
    f(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs, "state_snapshot_src_idxs");
    f(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs, "state_snapshot_dst_idxs");
    f(inp.state_read_idxs,         plan.state_read_idxs,         "state_read_idxs");
    f(inp.state_write_idxs,        plan.state_write_idxs,        "state_write_idxs");
    f(inp.state_write_pos,         plan.state_write_pos,         "state_write_pos");
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::string res = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        res += (i > 0 ? ", " : "") + std::to_string(values[i]);
    }
    return res + "]";
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const dsv4_comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_each_state_input(inp, plan, [](ggml_tensor * dst, const auto & src, const char *) {
        if (has_buffer(dst)) {
            GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
            set_data(dst, src.data(), src.size());
        }
    });

    if (ggml_tensor * dst = inp.kq_mask; has_buffer(dst)) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);
        GGML_ASSERT(kq_mask_fits(dst, plan.n_kv, n_tokens, n_stream));
        GGML_ASSERT(plan.n_visible.size() == n_tokens);

        // each query sees the first n_visible compressed rows
        with_mask_data(dst, [&](auto * data) {
            using T = std::remove_reference_t<decltype(*data)>;
            const T zero = llama_cast<T>(0.0f);
            const T ninf = llama_cast<T>(-INFINITY);

            for (uint32_t i = 0; i < n_tokens; ++i) {
                for (int64_t j = 0; j < plan.n_kv; ++j) {
                    *data++ = j < plan.n_visible[i] ? zero : ninf;
                }
            }
        });
    }

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const dsv4_comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;

    dsv4_each_state_input(inp, plan, [&](const ggml_tensor * t, const auto & v, const char *) {
        res &= t ? t->ne[0] == (int64_t) v.size() : v.empty();
    });

    if (plan.n_kv == 0) {
        return res && inp.kq_mask == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return res && inp.kq_mask != nullptr && kq_mask_fits(inp.kq_mask, plan.n_kv, n_tokens, n_stream);
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const dsv4_comp_plan & plan,
        const std::string & name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const std::string prefix = "dsv4_" + name + "_";

    dsv4_each_state_input(inp, plan, [&](ggml_tensor * & t, const auto & v, const char * suffix) {
        const ggml_type type = sizeof(v[0]) == sizeof(int64_t) ? GGML_TYPE_I64 : GGML_TYPE_I32;

        t = v.empty() ? nullptr : new_input(ctx, type, { (int64_t) v.size() }, (prefix + suffix).c_str());
    });

    if (plan.n_kv > 0) {
        const int64_t n_tokens = plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        // the lightning indexer needs an F16 mask
        inp.kq_mask = new_input(ctx, name == "lid" || cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32,
                { plan.n_kv, n_tokens/n_stream, 1, n_stream }, (prefix + "kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (has_buffer(self_k_idxs)) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (has_buffer(self_attn_mask.raw)) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);

    // all the masks have the streams of the CSA plan
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    const auto & ubatch = params.ubatch;

    const auto & plan_csa = mctx->get_csa_plan(ubatch);
    const auto & plan_hca = mctx->get_hca_plan(ubatch);
    const auto & plan_lid = mctx->get_lid_plan(ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    bool res = true;

    if (has_buffer(inp_raw->self_k_idxs)) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (has_buffer(inp_raw->self_attn_mask.raw)) {
        GGML_ASSERT(n_stream > 0);
        res &= kq_mask_fits(inp_raw->self_attn_mask.raw, raw_ctx->get_n_kv(), ubatch.n_tokens, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    ggml_tensor * mask = cross_attn_mask.raw;

    GGML_ASSERT(mask);

    const int64_t n_enc    = mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(!ubatch->equal_seqs());

    // a token sees the encoder outputs of its sequences
    with_mask_data(mask, [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;

        for (int64_t i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");

            for (int64_t j = 0; j < n_enc; ++j) {
                const auto & seqs = cross->seq_ids_enc[j];

                const bool visible = std::any_of(ubatch->seq_id[i], ubatch->seq_id[i] + ubatch->n_seq_id[i],
                        [&](llama_seq_id seq_id) { return seqs.count(seq_id) > 0; });

                data[i*n_enc + j] = llama_cast<T>(visible ? 0.0f : -INFINITY);
            }
        }
    });
}

template <typename attn_t, typename mctx_t>
void llm_graph_input_mem_hybrid_of<attn_t, mctx_t>::set_input(const llama_ubatch * ubatch) {
    set_attn_inputs(*inp_attn, mctx->get_attn(), ubatch, cparams.causal_attn);
    set_rs_inputs  (*inp_rs,   mctx->get_recr(), ubatch);
}

template <typename attn_t, typename mctx_t>
bool llm_graph_input_mem_hybrid_of<attn_t, mctx_t>::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const mctx_t *>(params.mctx);

    return can_reuse_attn(*inp_attn, mctx->get_attn(), params) &&
           can_reuse_rs  (*inp_rs,   mctx->get_recr(), params.ubatch);
}

template class llm_graph_input_mem_hybrid_of<llm_graph_input_attn_kv,      llama_memory_hybrid_context>;
template class llm_graph_input_mem_hybrid_of<llm_graph_input_attn_k,       llama_memory_hybrid_context>;
template class llm_graph_input_mem_hybrid_of<llm_graph_input_attn_kv_iswa, llama_memory_hybrid_iswa_context>;

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_mem_hybrid_of::set_input(ubatch);

    const auto * attn_ctx = mctx->get_attn();

    if (self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }
    if (self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    const auto * attn_ctx = mctx->get_attn();
    const int64_t n_tokens = params.ubatch.n_tokens;

    return can_reuse_attn(*inp_attn, attn_ctx, params, false, true) &&
           self_rel_pos->ne[0]     == attn_ctx->get_base()->get_n_kv() &&
           self_rel_pos->ne[1]     == n_tokens &&
           self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv() &&
           self_rel_pos_swa->ne[1] == n_tokens &&
           can_reuse_rs(*inp_rs, mctx->get_recr(), params.ubatch);
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // only the samplers of the sequences with an output in this ubatch
    std::unordered_set<llama_seq_id> active;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            active.insert(ubatch->seq_id[i][0]);
        }
    }

    for (auto seq_id : active) {
        const auto it = samplers.find(seq_id);
        if (it != samplers.end() && it->second->iface->backend_set_input) {
            it->second->iface->backend_set_input(it->second);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    return samplers == params.samplers;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * env = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = env ? atoi(env) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens = t_inp_embd = t_logits = t_embd = t_embd_pooled = t_h_nextn = nullptr;

    t_layer_inp.assign(LLAMA_MAX_LAYERS + 1, nullptr);

    for (auto * ts : { &t_sampled, &t_sampled_probs, &t_sampled_logits, &t_candidates, &t_sampling_all, &t_moe_ids }) {
        ts->clear();
    }

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // new[] leaves the reserve untouched; make_unique would zero it and make all its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ctx_compute.reset(ggml_init({ buf_compute_meta_size, buf_compute_meta.get(), /*.no_alloc =*/ true }));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    const auto set_output = [](ggml_tensor * t) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    };

    set_output(t_logits);
    set_output(t_embd);
    set_output(t_embd_pooled);
    set_output(t_h_nextn);

    // layer inputs that go to the device buffer are not read from the graph
    const auto & layer_inp = params.cparams.embeddings_layer_inp;
    for (size_t il = 0; il < layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
        if (layer_inp[il]) {
            GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
            ggml_set_output(t_layer_inp[il]);
        }
    }

    // the sampler chains are read on the host after the compute
    for (auto * t : t_sampling_all) {
        set_output(t);
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    // every input is asked: can_reuse also binds the input to the memory context of params
    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    moe_cache        (params.moe_cache),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
    res->set_params(params);
}

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}

ggml_tensor * llm_graph_context::build_cvec(ggml_tensor * cur, int il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_hadamard_input(ggml_tensor * w, ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;

    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }

    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // feature order from tiled [hd, nk, rep] to grouped [hd, rep, nk]
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        if (!ggml_is_contiguous(x)) {
            x = ggml_cont(ctx0, x);
        }
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);

    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors, rp.n_rot, sections, rp.type, rp.n_ctx_orig,
                rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig,
            rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

// a weight shared from the target model has its scales there
ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

// res is the matmul of w: sets its precision and adds the LoRA deltas of w, which read the primal cur
// (not the Hadamard-transformed input of a folded weight), through mul_mat_id when ids is given
static ggml_tensor * finish_lora_mm(const llm_graph_context & g, ggml_tensor * res, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids) {
    ggml_context * ctx0 = g.ctx0;

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    // after the NVFP4 default, so that the policy can ask for a higher precision
    g.prec_policy.apply(res, w);

    for (const auto & [lora, adapter_scale] : *g.loras) {
        llama_adapter_lora_weight * lw = lora->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        ggml_tensor * delta = ids ?
            ggml_mul_mat_id(ctx0, lw->b, ggml_mul_mat_id(ctx0, lw->a, cur, ids), ids) :
            ggml_mul_mat   (ctx0, lw->b, ggml_mul_mat   (ctx0, lw->a, cur));

        res = ggml_add(ctx0, res, ggml_scale(ctx0, delta, lw->get_scale(lora->alpha, adapter_scale)));
    }

    return res;
}

ggml_tensor * llm_graph_context::build_lora_mm(ggml_tensor * w, ggml_tensor * cur) const {
    ggml_tensor * res = ggml_mul_mat_ext(ctx0, w, build_hadamard_input(w, cur), get_weight_scale(w), get_input_scale(w));

    return finish_lora_mm(*this, res, w, cur, nullptr);
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(ggml_tensor * cur) const {
    const int64_t n_embd = cur->ne[0];

    // max|cur| over the rows of each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * amax = ggml_pool_1d(ctx0, ggml_abs(ctx0, cur), GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    // e = 2^clamp(ceil(log2(amax / 1024)), 0, 127)
    // 1024 and not 32768: x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    ggml_tensor * e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_scale(ctx0, ggml_log(ctx0, e), k_log2_e);
    e = ggml_clamp(ctx0, ggml_ceil(ctx0, e), 0.0f, 127.0f);
    e = ggml_exp(ctx0, ggml_scale(ctx0, e, k_ln_2));

    return { ggml_div(ctx0, cur, e), e };
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached) const {
    ggml_tensor * w_s = get_weight_scale(w);
    ggml_tensor * x_s = get_input_scale(w);

    ggml_tensor * cur_mm = build_hadamard_input(w, cur);

    // the experts and their scales in the MoE cache are in slot order
    ggml_tensor * experts = w;
    if (slots && cached) {
        experts = moe_cache->get_experts(w);
        w_s = w_s ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        x_s = x_s ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
    }

    ggml_tensor * res = ggml_mul_mat_id_ext(ctx0, experts, cur_mm, slots ? slots : ids, w_s, x_s);

    return finish_lora_mm(*this, res, w, cur, ids);
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:     cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS: cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
            cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur, n_embd_head, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    const float clamp = reshape ? hparams.f_clamp_kqv : 0.0f;

    ggml_tensor * q, * k, * v;

    if (layer.wqkv) {
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);

        // legacy or custom GGUFs may have a fused weight with separate Q/K/V biases
        ggml_tensor * qkv_b = layer.wqkv_b;
        if (!qkv_b && layer.wq_b && layer.wk_b && layer.wv_b) {
            qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
        }
        if (qkv_b) {
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (clamp > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -clamp, clamp);
            cb(qkv, "wqkv_clamped", il);
        }

        const size_t offs_k = ggml_row_size(qkv->type, n_embd_q);
        const size_t offs_v = ggml_row_size(qkv->type, n_embd_q + n_embd_k);

        const auto part = [&](int64_t n_embd_head, int64_t n_head, size_t offs) {
            return reshape ?
                ggml_view_3d(ctx0, qkv, n_embd_head, n_head, n_tokens, ggml_row_size(qkv->type, n_embd_head), qkv->nb[1], offs) :
                ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, n_embd_head*n_head, n_tokens, qkv->nb[1], offs));
        };

        q = part(n_embd_head_q, n_head_q, 0);
        k = part(n_embd_head_k, n_head_k, offs_k);
        v = part(n_embd_head_v, n_head_v, offs_v);
    } else {
        const auto proj = [&](ggml_tensor * w, ggml_tensor * b, const char * name, const char * name_clamped) {
            ggml_tensor * t = build_lora_mm(w, cur);
            if (reshape) {
                cb(t, name, il);
            }
            if (b) {
                t = ggml_add(ctx0, t, b);
                if (reshape) {
                    cb(t, name, il);
                }
            }
            if (clamp > 0.0f) {
                t = ggml_clamp(ctx0, t, -clamp, clamp);
                cb(t, name_clamped, il);
            }
            return t;
        };

        q = proj(layer.wq, layer.wq_b, "Qcur", "Qcur_clamped");
        k = proj(layer.wk, layer.wk_b, "Kcur", "Kcur_clamped");
        v = proj(layer.wv, layer.wv_b, "Vcur", "Vcur_clamped");

        if (reshape) {
            q = ggml_reshape_3d(ctx0, q, n_embd_head_q, n_head_q, n_tokens);
            k = ggml_reshape_3d(ctx0, k, n_embd_head_k, n_head_k, n_tokens);
            v = ggml_reshape_3d(ctx0, v, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);
    }

    return { q, k, v };
}

// swiglu with the gate activation capped at limit and up clamped to [-limit, limit]
// prefix: "ffn" or "ffn_moe", for the tensor names
static ggml_tensor * build_swiglu_limited(
        const llm_graph_context & g,
        ggml_tensor * gate,
        ggml_tensor * up,
        float limit,
        bool fused,
        const std::string & prefix,
        int il) {
    ggml_context * ctx0 = g.ctx0;
    ggml_tensor * cur;

    if (fused) {
        cur = ggml_swiglu_clamp(ctx0, gate, up, limit);
    } else {
        up = ggml_clamp(ctx0, up, -limit, limit);
        g.cb(up, (prefix + "_up_clamped").c_str(), il);
        ggml_tensor * gate_act = ggml_silu(ctx0, gate);
        g.cb(gate_act, (prefix + "_silu").c_str(), il);
        gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
        g.cb(gate_act, (prefix + "_silu_clamped").c_str(), il);
        cur = ggml_mul(ctx0, gate_act, up);
    }
    g.cb(cur, (prefix + "_swiglu_limited").c_str(), il);

    return cur;
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    // a parallel gate is multiplied with tmp after the activation, unless the activation takes both
    bool par = gate && type_gate == LLM_FFN_PAR;

    if (gate) {
        cur = build_lora_mm(gate, par ? cur : tmp);
        cb(cur, "ffn_gate", il);

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }
    } else {
        cur = tmp;
    }

    using op1_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *);
    using op2_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *);

    const auto unary = [&](op1_t op, const char * name) {
        cur = op(ctx0, cur);
        cb(cur, name, il);
    };

    // the split op takes a parallel gate and tmp at once
    const auto gated = [&](op2_t op_split, const char * name_split, op1_t op, const char * name, bool scaled = false) {
        if (par) {
            cur = op_split(ctx0, cur, tmp);
            cb(cur, name_split, il);
            par = false;
            return;
        }
        unary(op, name);
        if (scaled && act_scales) {
            cur = ggml_div(ctx0, cur, act_scales);
            cb(cur, "ffn_act", il);
        }
    };

    switch (type_op) {
        case LLM_FFN_SILU:
            if (par && il >= 0 && hparams.swiglu_clamp_shexp[il] > 1e-6f) {
                const bool fused = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT ||
                    (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
                cur = build_swiglu_limited(*this, cur, tmp, hparams.swiglu_clamp_shexp[il], fused, "ffn", il);
                par = false;
            } else {
                gated(ggml_swiglu_split, "ffn_swiglu", ggml_silu, "ffn_silu");
            }
            break;
        case LLM_FFN_GELU:      gated(ggml_geglu_split,     "ffn_geglu",     ggml_gelu,     "ffn_gelu",     true); break;
        case LLM_FFN_GELU_ERF:  gated(ggml_geglu_erf_split, "ffn_geglu_erf", ggml_gelu_erf, "ffn_gelu_erf", true); break;
        case LLM_FFN_RELU:      gated(ggml_reglu_split,     "ffn_reglu",     ggml_relu,     "ffn_relu");           break;
        case LLM_FFN_RELU_SQR:
            unary(ggml_relu, "ffn_relu");
            unary(ggml_sqr,  "ffn_sqr(relu)");
            break;
        case LLM_FFN_SWIGLU:    unary(ggml_swiglu,    "ffn_swiglu");    break;
        case LLM_FFN_GEGLU:     unary(ggml_geglu,     "ffn_geglu");     break;
        case LLM_FFN_GEGLU_ERF: unary(ggml_geglu_erf, "ffn_geglu_erf"); break;
        case LLM_FFN_REGLU:     unary(ggml_reglu,     "ffn_reglu");     break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (!par) {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            }
            // alpha and limit of gpt-oss
            cur = ggml_swiglu_oai(ctx0, cur, tmp, 1.702f, 7.0f);
            cb(cur, "ffn_swiglu_oai", il);
            par = false;
            break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (par) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    return build_moe_ffn(
        cur,
        gate_inp,  nullptr,
        up_exps,   nullptr,
        gate_exps, nullptr,
        down_exps, nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps, nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps);
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];

    // llama4 applies the router weights to the input of the experts instead of their output
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4;

    //
    // router: [n_expert, n_tokens]
    //

    ggml_tensor * logits = probs_in;
    if (logits == nullptr) {
        logits = build_lora_mm(gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:        probs = ggml_soft_max(ctx0, logits);                   break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:        probs = ggml_sigmoid(ctx0, logits);                    break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: probs = logits;                                        break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:  probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits));  break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // the experts are selected with the bias (DeepSeek V3), their weights are read from the unbiased probs
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 selects by the logits, its sigmoid comes after the top-k
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // only the experts of the n_group_used best groups can be selected (DeepSeek V3)
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_groups        = hparams.n_expert_groups;
        const int64_t n_exp_per_group = n_expert / n_groups;

        ggml_tensor * groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, n_groups, n_tokens);

        // a group scores the sum of its 2 best experts
        ggml_tensor * scores = ggml_argsort_top_k(ctx0, groups, 2);                                                  // [2, n_groups, n_tokens]
        scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, groups, 1, n_exp_per_group, n_groups, n_tokens), scores); // [1, 2, n_groups, n_tokens]
        scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, scores, scores->ne[1], scores->ne[2], scores->ne[3]));    // [1, n_groups, n_tokens]
        scores = ggml_reshape_2d(ctx0, scores, scores->ne[1], scores->ne[2]);                                        // [n_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // -inf for the other groups
        selection_probs = ggml_get_rows(ctx0, groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, groups, -INFINITY), selection_probs, expert_groups);
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens);
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    ggml_tensor * selected_experts = selected_experts_in; // [n_expert_used, n_tokens]
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used);
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    // grovemoe selects among the experts of all groups and runs the group of each selected one
    const bool by_group = arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert;
    if (by_group) {
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
    }
    probs = ggml_reshape_3d(ctx0, probs, 1, by_group ? hparams.n_expert : n_expert, n_tokens);

    //
    // weights of the selected experts: [1, n_expert_used, n_tokens]
    //

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts);
    cb(weights, "ffn_moe_weights", il);

    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights);
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // weights / (sum + 1e-20): the sum can be below the F16 clamp of the last branch
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // no division by zero: at least the smallest number that F16 represents
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum);
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    // early, so that the fused top-k kernels can be used
    ggml_build_forward_expand(gf, weights);

    // benchmark only: the expert GEMMs get random ids, the router above stays as it is
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // the fused top-k kernels write the router ids with the weights, so the ids have to stay alive until here:
        // this empty get_rows, which the backends skip, only adds that dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: the MoE cache and the expert copy read the ids on the device, where the router ids are
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    //
    // experts: [n_embd, n_expert_used, n_tokens]
    //

    // the experts selected by mm_ids up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and the scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;

        if (gate_up_exps) {
            // one projection [n_ff*2, n_expert_used, n_tokens], viewed as gate and up
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, mm_ids, cached);
            cb(gate_up, "ffn_moe_gate_up", il);

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            const auto half = [&](size_t offs) {
                return ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], offs);
            };
            cur = half(0);
            cb(cur, "ffn_moe_gate", il);
            up  = half(n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached);
            cb(up, "ffn_moe_up", il);

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, mm_ids, cached);
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        using op1_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *);
        using op2_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *);

        const auto gated = [&](op2_t op_split, const char * name_split, op1_t op, const char * name) {
            cur = has_gate ? op_split(ctx0, cur, up) : op(ctx0, cur);
            cb(cur, has_gate ? name_split : name, il);
        };

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps && il >= 0 && hparams.swiglu_clamp_exp[il] > 1e-6f) {
                    const bool fused = arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
                        arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) ||
                        arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH;
                    cur = build_swiglu_limited(*this, cur, up, hparams.swiglu_clamp_exp[il], fused, "ffn_moe", il);
                } else {
                    gated(ggml_swiglu_split, "ffn_moe_swiglu", ggml_silu, "ffn_moe_silu");
                }
                break;
            case LLM_FFN_SITU:
                {
                    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                    GGML_ASSERT(has_gate);
                    const float beta = hparams.situ_beta;
                    const float lb   = hparams.situ_linear_beta;

                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                    if (lb > 0.0f) {
                        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                    }
                    cur = ggml_mul(ctx0, act, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU: gated(ggml_geglu_split, "ffn_moe_geglu", ggml_gelu, "ffn_moe_gelu"); break;
            case LLM_FFN_RELU: gated(ggml_reglu_split, "ffn_moe_reglu", ggml_relu, "ffn_moe_relu"); break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                cur = ggml_swiglu_oai(ctx0, cur, up, 1.702f, 7.0f);
                cb(cur, "ffn_moe_swiglu_oai", il);
                break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                }
                cur = ggml_sqr(ctx0, ggml_relu(ctx0, cur));
                cb(cur, "ffn_moe_relu_sqr", il);
                break;
            default:
                GGML_ABORT("fatal error");
        }

        // these architectures need the activation of the down projection within F16 range, unless the backend
        // is asked for BF16; the amax op cannot be split across devices, so they are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, mm_ids, cached);
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // the output of an expert can be scaled by a norm weight and normalized before the router weights apply
    if (post_exp_norm) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    //
    // sum of the experts: [n_embd, n_tokens]
    //

    assert(n_expert_used > 0);

    // the count of the layer bounds the graph also during warmup; the views are expanded before the adds
    const uint32_t n_parts = hparams.n_expert_used(il);

    std::vector<ggml_tensor *> parts(n_parts);
    for (uint32_t i = 0; i < n_parts; ++i) {
        parts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, parts[i]);
    }

    ggml_tensor * moe_out = parts[0];

    for (uint32_t i = 1; i < n_parts; ++i) {
        moe_out = ggml_add(ctx0, moe_out, parts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_parts == 1) {
        // the view is not contiguous
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

//
// inputs
//

template <typename T>
static T * add_inp(llm_graph_result * res, std::unique_ptr<T> inp) {
    return static_cast<T *>(res->add_input(std::move(inp)));
}

ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // the graph holds one branch per kind of batch and selects the one of this ubatch, so that its
    // topology does not depend on the batch contents:
    //   0: token ids, looked up in tok_embd
    //   1: raw embeddings
    //   2: mixed (if supported): the token rows are set into a copy of the embd rows
    // the mixed branch has inputs of its own, as select branches must not share tensors
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_mixed_rows = has_mixed ? n_tok_rows(ubatch) : 0;

    const auto input = [&](ggml_type type, std::initializer_list<int64_t> ne, const char * name) {
        ggml_tensor * t = new_input(ctx0, type, ne);
        cb(t, name, -1);
        return t;
    };

    // ordered at the front of the graph: the rows are read from the host buffer before anything else runs
    const auto lookup = [&](ggml_tensor * ids) {
        ggml_tensor * rows = ggml_get_rows(ctx0, tok_embd, ids);
        ggml_build_forward_order(gf, rows);
        return rows;
    };

    // looked up rows to input embeddings: Hadamard inverse, LoRA deltas, padding to n_embd_inp
    const auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: h = s * (H z) restores the primal basis
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        for (const auto & [lora, adapter_scale] : *loras) {
            llama_adapter_lora_weight * lw = lora->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            // lora_b is not transposed
            ggml_tensor * delta = ggml_mul_mat(ctx0, lw->b, ggml_get_rows(ctx0, lw->a, ids));

            cur = ggml_add(ctx0, cur, ggml_scale(ctx0, delta, lw->get_scale(lora->alpha, adapter_scale)));
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, n_embd_inp - n_embd, 0, 0, 0);
        }

        return cur;
    };

    inp->tokens = input(GGML_TYPE_I32, { ubatch.n_tokens }, "inp_tokens");
    res->t_inp_tokens = inp->tokens;

    inp->embd = input(GGML_TYPE_F32, { n_embd_inp, ubatch.n_tokens }, "inp_embd");

    if (has_mixed) {
        inp->mixed_tokens = input(GGML_TYPE_I32, { n_mixed_rows }, "inp_mixed_tokens");
    }

    ggml_tensor * rows       = lookup(inp->tokens);
    ggml_tensor * rows_mixed = has_mixed ? lookup(inp->mixed_tokens) : nullptr;

    std::array<ggml_tensor *, 3> inps = {};

    inps[0] = build_tok(rows, inp->tokens);
    inps[1] = inp->embd;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = input(GGML_TYPE_I64, { n_mixed_rows }, "inp_mixed_slots");
        inp->mixed_embd  = input(GGML_TYPE_F32, { n_embd_inp, ubatch.n_tokens }, "inp_mixed_embd");

        // set_rows writes into its destination, hence the copy of the input
        ggml_tensor * tok = build_tok(rows_mixed, inp->mixed_tokens);
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), tok, inp->mixed_slots);

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    const auto cont = [&](ggml_tensor * t) {
        return ggml_is_contiguous(t) ? t : ggml_cont(ctx0, t);
    };

    // deepstack models scale the token rows only: raw embeddings are multimodal inputs
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        cur = ggml_scale(ctx0, cont(cur), hparams.f_embedding_scale);
    }

    // the scale of the token rows comes after the select, so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = input(GGML_TYPE_F32, { 1, ubatch.n_tokens }, "inp_scale_rows");

        cur = ggml_mul(ctx0, cont(cur), inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // the embeddings are materialized in the graph right away
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = new_input(ctx0, GGML_TYPE_I32, { n_tokens }, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    return new_input(ctx0, GGML_TYPE_F32, { n_embd_state, n_tokens }, "mtp_h_input");
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    ggml_tensor * cur = inp->pos = new_input(ctx0, GGML_TYPE_I32, { n_tokens*hparams.n_pos_per_embd() });
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    // 1x1xN broadcasts over the heads
    ggml_tensor * cur = inp->attn_scale = new_input(ctx0, GGML_TYPE_F32, { 1, 1, n_tokens });
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

// built also when every token is output: the topology must not depend on the number of outputs
// (pipeline parallelism needs a constant one)
ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    ggml_tensor * cur = inp->out_ids = new_input(ctx0, GGML_TYPE_I32, { n_outputs }, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    ggml_tensor * cur = inp->mean = new_input(ctx0, GGML_TYPE_F32, { n_tokens, ubatch.n_seqs_unq }, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    ggml_tensor * cur = inp->cls = new_input(ctx0, GGML_TYPE_I32, { ubatch.n_seqs_unq }, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        inp->ids = new_input(ctx0, GGML_TYPE_I32, { hparams.n_expert_used_max(), n_tokens });
        cb(inp->ids, "inp_moe_ids", -1);

        ts.push_back(inp->ids);

        res->add_input(std::move(inp));
    }

    // one tensor per shape, as each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    // before llama_encode() the shape is the largest one
    const bool has_enc = !cross->v_embd.empty();

    const int64_t n_embd = has_enc ? cross->n_embd : hparams.n_embd_inp();
    const int64_t n_enc  = has_enc ? cross->n_enc  : hparams.n_ctx_train;

    ggml_tensor * cur = inp->cross_embd = new_input(ctx0, GGML_TYPE_F32, { n_embd, n_enc }, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    ggml_tensor * cur = inp->pos_bucket = new_input(ctx0, GGML_TYPE_I32, { n_tokens, n_tokens }, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    ggml_tensor * cur = inp->pos_bucket = new_input(ctx0, GGML_TYPE_I32, { mctx_cur->get_n_kv(), n_tokens }, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_cont(ctx0, ggml_permute(ctx0, pos_bias, 2, 0, 1, 3));

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

//
// attention
//

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * bias_table,
         ggml_tensor * bias_indices,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // the batch is split into the streams of the cache
    const int64_t n_stream        = kv_rows ? kv_rows->ne[1] : k->ne[3];
    const int64_t n_stream_tokens = q->ne[2]/n_stream;

    // a stream steps over its tokens by nb[2]: q can be permuted (nope-only MLA), and then nb[3] != ne[2]*nb[2]
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], n_stream_tokens, n_stream, q->nb[1], q->nb[2], q->nb[2]*n_stream_tokens, 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    const float soft_cap = hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f;

    // the KQ mask with the bias that bias_indices gathers from bias_table, for attention without the indexed bias
    const auto dense_bias_mask = [&]() {
        ggml_tensor * table = ggml_cont(ctx0, ggml_permute(ctx0, bias_table, 1, 0, 2, 3));
        ggml_tensor * bias = ggml_get_rows(ctx0, table, bias_indices);
        bias = ggml_reshape_4d(ctx0, bias, q->ne[2], bias_indices->ne[0], q->ne[1], n_stream);
        bias = ggml_cont(ctx0, ggml_permute(ctx0, bias, 2, 0, 1, 3));
        cb(bias, "kq_b", il);

        ggml_tensor * mask = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        mask = ggml_add(ctx0, bias, mask);
        if (cparams.flash_attn) {
            mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
        }
        cb(mask, "kq_mask_rel_pos", il);
        return mask;
    };

    ggml_tensor * cur;

    // flash attention has no dense KQ bias
    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);

    if (use_flash_attn) {
        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // k and v are F32 when they do not come from a KV cache (e.g. an embedding model with non-causal attention)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }
        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        cur = kv_rows ?
            ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias, soft_cap) :
            ggml_flash_attn_ext     (ctx0, q, k, v, kq_mask,          kq_scale, hparams.f_max_alibi_bias, soft_cap);
        res->add_fused_node({ kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il });

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (bias_table) {
            ggml_flash_attn_ext_add_indexed_bias(cur, bias_table, bias_indices);

            // a device that does not run the indexed bias keeps plain flash attention, with the bias in the mask
            auto * dev = model.dev_layer(il);
            if ((!cparams.offload_kqv && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) || !ggml_backend_dev_supports_op(dev, cur)) {
                ggml_flash_attn_ext_add_indexed_bias(cur, nullptr, nullptr);
                cur->src[3] = dense_bias_mask();
            }
        }

        if (v_mla) {
            // a matrix-matrix product with n_tokens in dimension 1 is faster than broadcasting over the tokens;
            // the permutes only reinterpret the data
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_lora_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        if (bias_table) {
            kq_mask = dense_bias_mask();
        }

        // a cache type that needs a scale but exports none gets a unit scale
        const bool unit_k = ggml_needs_scale(k->type) && !k_scale;
        const bool unit_v = ggml_needs_scale(v->type) && !v_scale;
        if (unit_k || unit_v) {
            ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
            if (unit_k) {
                k_scale = unit_scale;
            }
            if (unit_v) {
                v_scale = unit_scale;
            }
        }

        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // kq = 30 * tanh(kq * attn_output_multiplier / 30)
            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        cb(kqv, "kqv", il);

        // MLA with the absorption optimization: back from MQA to MHA
        if (v_mla) {
            kqv = build_lora_mm(v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // the streams are joined again
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // everything between the KV store and the attention output runs on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

// the attention result cur through the inverse rotation of the cache (if any) and the output projection
static ggml_tensor * build_attn_out(
        const llm_graph_context & g,
        ggml_tensor * cur,
        ggml_tensor * rot,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        int il) {
    g.cb(cur, "kqv_out", il);

    if (rot) {
        cur = llama_mul_mat_hadamard(g.ctx0, cur, rot);
    }

    if (wo) {
        cur = g.build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(g.ctx0, cur, wo_b);
    }

    return cur;
}

// attention over a K/V cache, after storing the k_cur and v_cur that are given
// q_cur, k_cur and v_cur are expanded together, so that they are not reordered and the graph has fewer splits
// iswa: the cache is one of the two of an iswa cache, whose build_attn differs in the expand order and in training
// k_rot, v_rot: the rotations of the cache for this layer, or nullptr
static ggml_tensor * build_attn_kv(
        const llm_graph_context & g,
        const llama_kv_cache_context * mctx,
        bool iswa,
        ggml_tensor * k_rot,
        ggml_tensor * v_rot,
        ggml_tensor * k_idxs,
        ggml_tensor * v_idxs,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias_table = nullptr,
        ggml_tensor * bias_indices = nullptr) {
    ggml_context * ctx0 = g.ctx0;
    ggml_cgraph  * gf   = g.gf;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot && v_cur) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
    }

    ggml_tensor * k_scale = mctx->get_k_scale(il);
    ggml_tensor * v_scale = mctx->get_v_scale(il);

    if (k_cur && k_scale) {
        k_cur = ggml_div(ctx0, k_cur, k_scale);
    }
    if (v_cur && v_scale) {
        v_cur = ggml_div(ctx0, v_cur, v_scale);
    }

    // the plain cache expands k last, for the rope fusion that writes straight into the cache
    ggml_build_forward_expand(gf, q_cur);
    for (ggml_tensor * t : { iswa ? k_cur : v_cur, iswa ? v_cur : k_cur }) {
        if (t) {
            ggml_build_forward_expand(gf, t);
        }
    }

    // in training the whole sequence is in the batch, which is attended instead of the cache
    const bool use_kv_cur = g.cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx->get_n_kv() == g.n_tokens);
    }

    if (!use_kv_cur || (iswa && g.hparams.n_layer_kv_from_start >= 0)) {
        if (k_cur) {
            ggml_build_forward_expand(gf, mctx->cpy_k(ctx0, k_cur, k_idxs, il));
        }
        if (v_cur) {
            ggml_build_forward_expand(gf, mctx->cpy_v(ctx0, v_cur, v_idxs, il));
        }
    }

    ggml_tensor * k = use_kv_cur ? k_cur : mctx->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx->get_v(ctx0, il);

    ggml_tensor * cur = g.build_attn_mha(q_cur, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, 0, kq_scale, il,
            bias_table, bias_indices, k_scale, v_scale);

    return build_attn_out(g, cur, v_rot, wo, wo_b, il);
}

// attention over a cache that holds K only: its first n_embd_v elements are the V (MLA-style)
// k_cur is stored if given; expand_v_cur is only expanded with q_cur and k_cur, see build_attn_kv
// k_rot: the rotation of the cache for this layer, or nullptr
static ggml_tensor * build_attn_k(
        const llm_graph_context & g,
        const llama_kv_cache_context * mctx,
        ggml_tensor * k_rot,
        ggml_tensor * k_idxs,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
            int64_t   n_embd_v,
            int64_t   n_kv_max,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * expand_v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) {
    ggml_context * ctx0 = g.ctx0;
    ggml_cgraph  * gf   = g.gf;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // k last, for the rope fusion that writes straight into the cache
    for (ggml_tensor * t : { q_cur, expand_v_cur, k_cur }) {
        if (t) {
            ggml_build_forward_expand(gf, t);
        }
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, mctx->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    ggml_tensor * k = mctx->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = g.build_attn_mha(q_cur, k, v, kq_b, kq_mask, kv_rows, sinks, v_mla, n_kv_max, kq_scale, il);

    return build_attn_out(g, cur, k_rot, wo, wo_b, il);
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention needs an F16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // the KV are the tokens of the batch, padded as the KV cache pads (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = new_input(ctx0, type_mask, { n_kv, n_tokens, 1, 1 });
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = new_input(ctx0, type_mask, { n_kv, n_tokens, 1, 1 });
    }

    return add_inp(res, std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & mask = hparams.is_swa(il) ? inp->self_attn_mask_swa : inp->self_attn_mask;

    // [TAG_NO_CACHE_PAD]
    // K, V and the KQ bias are zero-padded up to the KV dimension of the mask
    const int64_t n_kv_pad = mask.raw->ne[0] - k_cur->ne[2];

    ggml_tensor * k = ggml_pad(ctx0, k_cur, 0, 0, n_kv_pad, 0);
    ggml_tensor * v = ggml_pad(ctx0, v_cur, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q_cur, k, v, kq_b, mask.raw, mask.rows, sinks, v_mla, 0, kq_scale, il);

    return build_attn_out(*this, cur, nullptr, wo, wo_b, il);
}

static std::unique_ptr<llm_graph_input_attn_kv> new_attn_inp_kv(const llm_graph_context & g, const llama_kv_cache_context * mctx) {
    GGML_ASSERT(g.hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

    auto inp = std::make_unique<llm_graph_input_attn_kv>(g.hparams, g.cparams, mctx);

    inp->self_k_idxs = mctx->build_input_k_idxs(g.ctx0, g.ubatch);
    inp->self_v_idxs = mctx->build_input_v_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask = new_attn_mask(g.ctx0, mctx, g.ubatch, g.cparams);

    inp->self_k_rot = mctx->get_k_rot();
    inp->self_v_rot = mctx->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    return add_inp(res, new_attn_inp_kv(*this, static_cast<const llama_kv_cache_context *>(mctx)));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_ASSERT(v_mla == nullptr);

    return build_attn_kv(*this, inp->mctx, false, inp->self_k_rot[il], inp->self_v_rot[il],
            inp->get_k_idxs(), inp->get_v_idxs(), inp->self_attn_mask.raw, inp->self_attn_mask.rows,
            wo, wo_b, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il);
}

// dense mask only; the caller checks the SWA type of the cache
static std::unique_ptr<llm_graph_input_attn_k> new_attn_inp_k(const llm_graph_context & g, const llama_kv_cache_context * mctx) {
    auto inp = std::make_unique<llm_graph_input_attn_k>(g.hparams, g.cparams, mctx);

    inp->self_k_idxs = mctx->build_input_k_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask.raw = new_kq_mask(g.ctx0, mctx, g.ubatch, g.cparams);

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

    return add_inp(res, new_attn_inp_k(*this, static_cast<const llama_kv_cache_context *>(mctx)));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    return build_attn_k(*this, inp->mctx, nullptr, inp->get_k_idxs(), inp->self_attn_mask.raw, inp->self_attn_mask.rows,
            v_cur->ne[0], 0, wo, wo_b, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il);
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({ LLM_FUSED_OP_TOP_K_MASK, cur, il });

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // set_rows unmasks the cells of top_k in a mask that is all -inf, viewed with rows of one element:
    //   mask  [n_kv,    n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    //   top_k [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * masked = ggml_fill(ctx0, kq_mask, -INFINITY);
    masked = ggml_view_4d(ctx0, masked, 1, masked->ne[0], masked->ne[1], masked->ne[3], masked->nb[0], masked->nb[1], masked->nb[2], 0);

    ggml_tensor * idxs = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // the zeros to set: [1, n_top_k, n_batch, n_stream]
    ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, idxs->ne[0], idxs->ne[1], idxs->ne[2]), 0.0f);

    ggml_tensor * top = ggml_set_rows(ctx0, masked, zeros, idxs);

    // back to [n_kv, n_batch, 1, n_stream]
    top = ggml_view_4d(ctx0, top, top->ne[1], top->ne[2], 1, top->ne[3], top->nb[2], top->nb[3], top->nb[3], 0);

    // what kq_mask masks stays masked
    return ggml_add(ctx0, top, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // top_k indexes the cells, and the indexer mask is built the same way: when it has the type of
    // the MLA mask it is used instead, so that the MLA mask is not allocated if no other layer reads it
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    return build_attn_k(*this, inp->mctx->get_mla(), nullptr, inp->get_k_idxs_mla(), build_top_k_mask(kq_mask, top_k, il), nullptr,
            v_cur ? v_cur->ne[0] : v_mla->ne[0], top_k->ne[0], wo, wo_b, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & mask = is_swa ? inp->self_attn_mask_swa : inp->self_attn_mask;

    return build_attn_kv(*this, is_swa ? inp->mctx->get_swa() : inp->mctx->get_base(), true,
            is_swa ? inp->self_k_rot_swa[il]  : inp->self_k_rot[il],
            is_swa ? inp->self_v_rot_swa[il]  : inp->self_v_rot[il],
            is_swa ? inp->get_k_idxs_swa()    : inp->get_k_idxs(),
            is_swa ? inp->get_v_idxs_swa()    : inp->get_v_idxs(),
            mask.raw, mask.rows, wo, wo_b, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & mask = is_swa ? inp->self_attn_mask_swa : inp->self_attn_mask;

    return build_attn_k(*this, is_swa ? inp->mctx->get_swa() : inp->mctx->get_base(),
            is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il],
            is_swa ? inp->get_k_idxs_swa()   : inp->get_k_idxs(),
            mask.raw, mask.rows, v_cur->ne[0], 0, wo, wo_b, q_cur, k_cur, nullptr, kq_b, sinks, v_mla, kq_scale, il);
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention needs an F16 mask
    inp->cross_attn_mask.raw = new_input(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, { n_enc, n_tokens, 1, 1 });

    return add_inp(res, std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & mask = inp->cross_attn_mask;

    ggml_tensor * cur = build_attn_mha(q_cur, k_cur, v_cur, kq_b, mask.raw, mask.rows, sinks, v_mla, 0, kq_scale, il);

    return build_attn_out(*this, cur, nullptr, wo, wo_b, il);
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> new_attn_inp_k_dsa(const llm_graph_context & g, const llama_kv_cache_dsa_context * mctx) {
    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(g.hparams, g.cparams, mctx);

    const auto * mla = mctx->get_mla();
    const auto * lid = mctx->get_lid();

    inp->self_k_idxs_mla = mla->build_input_k_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask_mla.raw = new_kq_mask(g.ctx0, mla, g.ubatch, g.cparams);

    inp->self_k_idxs_lid = lid->build_input_k_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask_lid.raw = new_kq_mask(g.ctx0, lid, g.ubatch, g.cparams, true);

    inp->self_k_rot_lid = lid->get_k_rot();

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    return add_inp(res, new_attn_inp_k_dsa(*this, static_cast<const llama_kv_cache_dsa_context *>(mctx)));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = new_attn_inp_k_dsa(*this, mctx_cur->get_dsa());
    auto inp_swa = new_attn_inp_k   (*this, mctx_cur->get_swa());

    return add_inp(res, std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();

    GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

    inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
    inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

    inp->self_attn_mask.raw = new_kq_mask(ctx0, mctx_base, ubatch, cparams);

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_cur->get_idx()->build_input_k_idxs(ctx0, ubatch);
    }

    return add_inp(res, std::move(inp));
}

// dense: the masks never have rows
static std::unique_ptr<llm_graph_input_attn_kv_iswa> new_attn_inp_kv_iswa(
        const llm_graph_context & g,
        const llama_kv_cache_iswa_context * mctx,
        bool dense = false) {
    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(g.hparams, g.cparams, mctx);

    const auto * base = mctx->get_base();
    const auto * swa  = mctx->get_swa();

    const auto mask = [&](const llama_kv_cache_context * cache) {
        llm_attn_mask res;
        if (dense) {
            res.raw = new_kq_mask(g.ctx0, cache, g.ubatch, g.cparams);
        } else {
            res = new_attn_mask(g.ctx0, cache, g.ubatch, g.cparams);
        }
        return res;
    };

    inp->self_k_idxs = base->build_input_k_idxs(g.ctx0, g.ubatch);
    inp->self_v_idxs = base->build_input_v_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask = mask(base);

    inp->self_k_idxs_swa = swa->build_input_k_idxs(g.ctx0, g.ubatch);
    inp->self_v_idxs_swa = swa->build_input_v_idxs(g.ctx0, g.ubatch);

    inp->self_attn_mask_swa = mask(swa);

    inp->self_k_rot = base->get_k_rot();
    inp->self_v_rot = base->get_v_rot();

    inp->self_k_rot_swa = swa->get_k_rot();
    inp->self_v_rot_swa = swa->get_v_rot();

    return inp;
}

llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

    return add_inp(res, new_attn_inp_kv_iswa(*this, static_cast<const llama_kv_cache_iswa_context *>(mctx)));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    const auto * base = mctx_cur->get_base();
    const auto * swa  = mctx_cur->get_swa();

    inp->self_k_idxs        = base->build_input_k_idxs(ctx0, ubatch);
    inp->self_attn_mask.raw = new_kq_mask(ctx0, base, ubatch, cparams);

    inp->self_k_idxs_swa        = swa->build_input_k_idxs(ctx0, ubatch);
    inp->self_attn_mask_swa.raw = new_kq_mask(ctx0, swa, ubatch, cparams);

    inp->self_k_rot     = base->get_k_rot();
    inp->self_k_rot_swa = swa->get_k_rot();

    return add_inp(res, std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    // all the masks have the streams of the CSA plan
    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(ubatch.n_tokens%n_stream == 0);

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);

    inp_raw->self_attn_mask.raw = new_kq_mask(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, raw_ctx->get_n_kv(), ubatch.n_tokens, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();

    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);

    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return add_inp(res, std::move(inp));
}

//
// recurrent
//

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {
    GGML_UNUSED(rs_size);

    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // clears the state rs_zero, which is then copied to the other cleared states; an empty view if there is none
    const bool has_zero = rs_zero >= 0;
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*has_zero, rs_zero*states->nb[1]*has_zero);
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // one gather of the states i0..n_rs (those of the ubatch, then the extra ones); its size follows n_rs,
    // so that the reserved graph covers every split. all the copy destinations are in [rs_head, rs_head + n_rs)
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place and are read where they were gathered
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // the gathered states move into their cells and are read from the cache; states that are in place
        // already move no row, which changes the sizes but not the topology
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));

        // a view of the cache: its readers run after the move and before the new states are stored
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // the extra states (n_seqs..n_rs) are not changed any further
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> new_rs_inp(const llm_graph_context & g, const llama_memory_recurrent_context * mctx) {
    ggml_context * ctx0 = g.ctx0;

    auto inp = std::make_unique<llm_graph_input_rs>(mctx);

    const int64_t n_rs   = mctx->get_n_rs();
    const int64_t n_seqs = g.ubatch.n_seqs;

    inp->s_copy = new_input(ctx0, GGML_TYPE_I32, { n_rs }, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx->get_head();
    inp->rs_z = mctx->get_rs_z();

    inp->rs_in_place = mctx->get_rs_in_place();
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->has_rep = mctx->get_rs_replay();
    if (inp->has_rep) {
        // conv windows of the model: the delta-net conv and the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = g.hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = g.hparams.ple_conv_state() > 0 ? (int64_t) (g.hparams.ple_conv_kernel - 1)*g.hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = g.cparams.n_rs_seq + 1;

        inp->rep_cols = new_input(ctx0, GGML_TYPE_I32, { inp->n_conv, n_seqs }, "rs_rep_cols");

        const auto window = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = window(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? window(n_conv_p) : nullptr;

        inp->rep_n = new_input(ctx0, GGML_TYPE_I32, { n_seqs }, "rs_rep_n");
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    return add_inp(res, new_rs_inp(*this, static_cast<const llama_memory_recurrent_context *>(mctx)));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * mctx_cur = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // a context either keeps snapshots or not, so the shape of the graph is stable
    const bool from_cache = !gathered && !mctx_cur->get_rs_snapshots();

    // the gather is F32, so states that are read from the cache have to be F32 as well
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32);

    // a custom getter reads the states of the ubatch from the cache itself, so the gather leaves out the first
    // state: it still has the n_rs - n_seqs extra states, and nothing to copy for a ubatch of a single sequence
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    mctx_cur->get_n_rs(), mctx_cur->get_head(), mctx_cur->get_size(), mctx_cur->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x, n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s, n_cols*channels, n_seqs, row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // the last n_rs_seq + 1 tokens of a sequence of the batch are in one ubatch (the n_keep_tail of split_equal())
    // a rollback of k tokens reads slot k and the memory only allows k < n (see rs_max), so slots from n on stay unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // the slot order {K-1, ..., 0} is built per conv layer, on its device, with a size that does not depend
    // on the ubatch, so that the reserved graph covers every ubatch; its tail {Kw-1, ..., 0} is used
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w and is the rollback slot Kw - 1 - w;
    // the windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x, n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // the cells of this ubatch as [n_cols, slot, channel, seq]
    ggml_tensor * slots = ggml_view_4d(ctx0, s, n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const int64_t n_seqs = ubatch.n_seqs;

    ggml_tensor * token_shift = build_rs(inp, mctx_cur->get_r_l(il), hparams.n_embd_r(), n_seqs);

    return ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, hparams.token_shift_count, n_seqs);
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const int64_t n_seqs = ubatch.n_seqs;

    ggml_tensor * r_l = mctx_cur->get_r_l(il);

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, hparams.n_embd * n_seqs * hparams.token_shift_count, 0),
        ggml_view_1d(ctx0, r_l, hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*mctx_cur->get_head()*ggml_element_size(r_l)));
}

//
// hybrid
//

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = new_rs_inp     (*this, mctx_cur->get_recr());
    auto inp_attn = new_attn_inp_kv(*this, mctx_cur->get_attn());

    return add_inp(res, std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

    auto inp_rs   = new_rs_inp    (*this, mctx_cur->get_recr());
    auto inp_attn = new_attn_inp_k(*this, mctx_cur->get_attn());

    return add_inp(res, std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs   = new_rs_inp          (*this, mctx_cur->get_recr());
    auto inp_attn = new_attn_inp_kv_iswa(*this, mctx_cur->get_attn());

    return add_inp(res, std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_rs = new_rs_inp(*this, mctx_cur->get_recr());

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    auto inp_attn = new_attn_inp_kv_iswa(*this, attn_ctx, true);

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos     = new_input(ctx0, GGML_TYPE_I32, { attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens }, "attn_inp_rel_pos");
    inp->self_rel_pos_swa = new_input(ctx0, GGML_TYPE_I32, { attn_ctx->get_swa()->get_n_kv(),  ubatch.n_tokens }, "attn_inp_rel_pos_swa");

    return add_inp(res, std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias_table,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    GGML_ASSERT(mask.rows == nullptr);

    return build_attn_kv(*this, is_swa ? inp_attn->mctx->get_swa() : inp_attn->mctx->get_base(), true,
            is_swa ? inp_attn->self_k_rot_swa[il] : inp_attn->self_k_rot[il],
            is_swa ? inp_attn->self_v_rot_swa[il] : inp_attn->self_v_rot[il],
            is_swa ? inp_attn->get_k_idxs_swa()   : inp_attn->get_k_idxs(),
            is_swa ? inp_attn->get_v_idxs_swa()   : inp_attn->get_v_idxs(),
            mask.raw, nullptr, wo, wo_b, q_cur, k_cur, v_cur, nullptr, sinks, nullptr, kq_scale, il,
            bias_table, is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos);
}

//
// outputs
//

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = build_lora_mm(dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = build_lora_mm(dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    const auto pool_mean = [&]() {
        ggml_tensor * inp_mean = build_inp_mean();
        return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
    };

    const auto pool_row = [&]() {
        ggml_tensor * inp_cls = build_inp_cls();
        return ggml_get_rows(ctx0, inp, inp_cls);
    };

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            cur = inp;
            break;
        case LLAMA_POOLING_TYPE_MEAN:
            cur = pool_mean();
            break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            cur = pool_row();
            break;
        case LLAMA_POOLING_TYPE_RANK:
            // modern bert with classifier_pooling = "mean" takes the mean before its head and classifier
            cur = hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN ? pool_mean() : pool_row();

            // classification head
            if (cls) {
                cur = build_lora_mm(cls, cur);
                if (cls_b) {
                    cur = ggml_add(ctx0, cur, cls_b);
                }
                cur = ggml_unary(ctx0, cur, hparams.act_cls);
                if (cls_norm) {
                    cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                }
            }

            // the projection to the classes, which some rerankers do not have (e.g. jina-reranker-v1-tiny-en)
            if (cls_out) {
                cur = build_lora_mm(cls_out, cur);
                if (cls_out_b) {
                    cur = ggml_add(ctx0, cur, cls_out_b);
                }
            }

            // the qwen3 reranker outputs probabilities
            if (model.arch == LLM_ARCH_QWEN3 || model.arch == LLM_ARCH_QWEN3VL) {
                cur = ggml_soft_max(ctx0, cur);
            }
            break;
        default:
            GGML_ABORT("unknown pooling type");
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence and has no use for the LM head
    if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
        res->t_logits = nullptr;
    }

    // the models only declare t_logits: the LM head is computed when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = new_input(ctx0, GGML_TYPE_I64, { n_tokens });

    // a row is [layer_0 | layer_1 | ...], the enabled layers in ascending order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only used for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = new_input(ctx0, GGML_TYPE_I64, { n_tokens });

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    res->add_input(std::make_unique<llm_graph_input_sampling>(samplers));

    // t_logits has a row per output of the ubatch: the rows of each sequence
    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    for (auto * ts : { &res->t_sampled, &res->t_sampled_probs, &res->t_sampled_logits, &res->t_candidates }) {
        ts->resize(n_rows, nullptr);
    }

    // the padding row gives a chain without a row of the ubatch a valid input, also when there is no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & [seq_id, sampler] : samplers) {
        if (sampler->iface->backend_reset) {
            sampler->iface->backend_reset(sampler);
        }
    }

    std::array<ggml_tensor *, 2> outs = { res->t_logits, nullptr };

    // every sampler builds n_outputs_max_per_seq chains, as the reserve does, so that the topology does not depend
    // on the rows that the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const size_t n_active = it != sampling_rows.end() ? it->second.size() : 0;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < n_active;
            const uint32_t row    = active ? it->second[i] : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            llama_sampler_data data = { logits_seq, nullptr, nullptr, nullptr };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            const std::pair<ggml_tensor *, std::vector<ggml_tensor *> *> results[] = {
                { data.sampled,    &res->t_sampled        },
                { data.probs,      &res->t_sampled_probs  },
                { data.logits,     &res->t_sampled_logits },
                { data.candidates, &res->t_candidates     },
            };

            for (const auto & [t, rows] : results) {
                if (t == nullptr) {
                    continue;
                }

                res->t_sampling_all.push_back(t);

                if (active) {
                    (*rows)[row] = t;
                }
                outs[1] = t;
                ggml_build_forward_select(gf, outs.data(), outs.size(), active ? 1 : 0);
            }
        }
    }
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    const int64_t max_distance = 128;

    // half of the buckets for each direction
    if (bidirectional) {
        n_buckets >>= 1;
    }

    // one bucket per distance below max_exact, logarithmic ones up to max_distance
    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);

    return relative_bucket + (relative_position < max_exact ? relative_position : relative_position_if_large);
}
