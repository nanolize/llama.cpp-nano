#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn has them
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the input of the experts
};

// result of llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] cache slots of the selected experts; nullptr: the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] the misses computed from the host experts, -1 elsewhere; or nullptr
};

// Builds the selected experts up to the down projection: [n_embd, n_expert_used, n_tokens].
// mm_ids selects the expert weights, in the cache if cached; cur is the input and ids the selected experts
// (for biases and scales).
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// Keeps the experts that MoE layers with host-resident experts use recently and often in a device buffer.
// Each layer has a slot map in host memory; when the scheduler copies it to the device, the copy callback
// uploads the experts that are missing.
class llama_moe_cache {
public:
    // backends: all backends of the context with their buffer types; each GPU caches the layers assigned
    //           to it, with its share of size bytes
    // cpu_share: share of the misses that the CPU computes instead of an upload
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the cache tensor that stands for the expert tensor w, or nullptr
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // First step of a MoE layer, after the experts are selected and before their matmuls: looks the
    // selected experts up in the cache. Without slots the layer does not use the cache for this ubatch.
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // Second step, for a lookup with slots: the experts from the cache, plus the misses from the host
    // experts if the lookup has them. build is called before this returns.
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // scales of w on the device: per expert in slot order, or a copy of a scale of one value
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // copy callback of ggml_backend_sched; false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // For large batches, which upload their experts: copies the run of cached experts of w that starts at
    // expert e and ends at last or before, to dst, the device copy of w. Returns the experts copied.
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
