#pragma once

// Staging header: API that is not in llama.h yet. C++ is allowed and nothing here is stable.

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

LLAMA_API std::vector<llm_arch> llama_arch_all();
LLAMA_API const char * llama_arch_name(llm_arch arch); // "unknown" for an arch without a name
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);
LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);
LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// The returned graph is valid until the next call.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(struct llama_context * ctx, uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs);

LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(const llama_model * model, const llama_model_quantize_params * params);
LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_embd_head_k, n_embd_head_v;
};

// A model without tensors, for the quantization tests; free it with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

LLAMA_API bool llama_quant_tensor_allows_quantization(const quantize_state_impl * qs, const ggml_tensor * tensor);

// result_types has n_tensors elements; every tensor must pass llama_quant_tensor_allows_quantization().
LLAMA_API void llama_quant_compute_types(quantize_state_impl * qs, llama_ftype ftype, ggml_tensor ** tensors, ggml_type * result_types, size_t n_tensors);

// bytes held in one buffer type
struct llama_memory_breakdown_data {
    size_t model   = 0;
    size_t context = 0;
    size_t compute = 0;

    size_t total() const { return model + context + compute; }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);
LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);
// the buffers a state write of this memory reads, none for an empty cache
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// KV cache attention rotation of the contexts created from this model afterwards (for tests).
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// What a decision head (clef, vllm-decision2) reads of a batch entry. Entries of one value in a row are one span,
// spans are separated by NONE entries, and an option belongs to the last question before it.
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0,
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1,
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4,
};
// The embeddings output then has one value per entry: row i is the score of option i.
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// group 0 is the shared state, k > 0 the k-th question packed after it in the same sequence (contexts without memory only)
LLAMA_API bool llama_batch_ext_set_decision_group(struct llama_batch_ext * batch, int32_t idx, int32_t group);

// nullptr past the last label
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Token embedding matrix as F32 (n_embd * n_vocab values). Returns the number of values, also when out is nullptr, 0 on error.
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);
// Rows of the given tokens only, in order. Returns the number of values written, 0 on error.
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: tokens the output lags behind the audio input, else 0
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// sequence seq_id is paired with the unconditional sequence n_seq_max / 2 + seq_id of a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
