#include "llama-context.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-sampler.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

static const double MiB = 1024.0*1024.0;

static bool is_hadamard_mul(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && ((const int32_t *) t->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD;
}

// Throws unless every matmul with a folded weight reads an activation that went through the weight's Hadamard
// transform, and every row read of a latent table goes through the inverse one. A model graph that skips the
// transform helpers would otherwise compute wrong results silently.
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, which needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    if (moe_cache) {
        for (const auto & [w, transform] : rotations) {
            if (const ggml_tensor * cached = moe_cache->get_experts(w)) {
                forward.emplace(cached, transform);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    const int n_nodes = ggml_graph_n_nodes(gf);

    std::map<const ggml_tensor *, bool> lookups; // row reads of latent tables -> inverse transform seen

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        const ggml_tensor * w    = node->src[0];

        if (node->op == GGML_OP_GET_ROWS && inverses.count(w)) {
            lookups.emplace(node, false);
        } else if (is_hadamard_mul(node)) {
            const auto it = lookups.find(unwrap(node->src[1]));
            if (it != lookups.end()) {
                it->second = true;
            }
        } else if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            const auto it = forward.find(w);
            if (it == forward.end()) {
                if (inverses.count(w)) {
                    throw std::runtime_error(format(
                        "Hadamard-latent table '%s' is used as a head without a forward transform", w->name));
                }
                continue;
            }

            const ggml_tensor * act = unwrap(node->src[1]);
            if (!act || !is_hadamard_mul(act) || act->src[0] != it->second.rot) {
                throw std::runtime_error(format(
                    "Hadamard-folded weight '%s' is consumed without its activation transform; "
                    "this graph's matmul path does not support prism.hadamard folding",
                    w->name));
            }
        }
    }

    for (const auto & [lookup, transformed] : lookups) {
        if (transformed) {
            continue;
        }

        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * user = ggml_graph_node(gf, i);
            for (int s = 0; s < GGML_MAX_SRC && user->src[s]; ++s) {
                if (unwrap(user->src[s]) == lookup) {
                    LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                            __func__, lookup->name, ggml_op_name(user->op), user->name, s,
                            ((const int32_t *) user->op_params)[1]);
                }
            }
        }

        throw std::runtime_error(format(
            "Hadamard-latent table '%s' is read without the inverse transform",
            lookup->src[0]->name));
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> users;

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; ++j) {
            if (node->src[j]->flags & GGML_TENSOR_FLAG_INPUT) {
                users[node->src[j]].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// llama_context

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cparams(),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;
    const auto   arch    = model.arch;

    // cparams starts zeroed: only what differs from that is set here

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // the delta-net models keep one state with the inputs of the last ubatch and replay the kept tokens
    switch (arch) {
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_RAON1_MINI:
            cparams.rs_replay = cparams.n_rs_seq > 0;
            break;
        default:
            break;
    }

    auto or_model = [](float value, float of_model) { return value >= 0.0f ? value : of_model; };

    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = or_model(params.yarn_ext_factor,  hparams.yarn_ext_factor);
    cparams.yarn_attn_factor = or_model(params.yarn_attn_factor, hparams.yarn_attn_factor);
    cparams.yarn_beta_fast   = or_model(params.yarn_beta_fast,   hparams.yarn_beta_fast);
    cparams.yarn_beta_slow   = or_model(params.yarn_beta_slow,   hparams.yarn_beta_slow);
    cparams.embeddings       = params.embeddings;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;

    // id n_layer() is the output of the last layer
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1, {nullptr, 0});

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx           = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base  = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx
                            : hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn
                            :                                hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    {
        const bool is_draft     = arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH;
        const bool needs_other  = arch == LLM_ARCH_GEMMA4_ASSISTANT ||
                                  (is_draft && (model.tok_embd == nullptr || model.output == nullptr));

        if (needs_other && params.ctx_other == nullptr) {
            throw std::runtime_error(
                    (arch == LLM_ARCH_GEMMA4_ASSISTANT ? "Gemma4Assistant" : model.arch_name()) +
                    " requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        // DFlash reads the layer input device buffer of its target
        if (needs_other || arch == LLM_ARCH_DFLASH) {
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f;
    }

    if (cparams.yarn_ext_factor < 0.0f) {
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        if (hparams.rope_yarn_log_mul != 0.0f) {
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // mscale is taken as 1, except for DeepSeek V2 whose config gives it the value of mscale_all_dims
            const float mscale = arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f ? mscale_all_dims : 1.0f;

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // cancels the factor that the rope op applies itself when yarn_ext_factor != 0
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        cparams.pooling_type = hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED ? LLAMA_POOLING_TYPE_NONE : hparams.pooling_type;
    }

    cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED
        ? hparams.causal_attn
        : params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is that of ctx_other, so its flash attention setting is taken instead of probing here:
    // a probe that turns it off for this context alone breaks a quantized V cache
    if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    // resolved in resolve_fused_ops(); the top-k mask is only built by the indexer models
    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;
    cparams.fused_top_k_mask   = true;
    cparams.auto_ftkm          = hparams.indexer_top_k > 0;

    // causal attention cannot take more than the context in one batch
    cparams.n_batch  = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;
    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0
        ? cparams.n_outputs_max
        : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // before the first reserve, so that the samplers are part of the reserved graphs
    for (size_t i = 0; params.samplers != nullptr && i < params.n_samplers; ++i) {
        const auto & config = params.samplers[i];

        if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
            throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
        }

        if (set_sampler(config.seq_id, config.sampler)) {
            LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, llama_sampler_chain_n(config.sampler));
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // the pools of Hy4 flash gather their members from a single KV stream
    if (arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // fused_kv_rows is resolved after flash attention in resolve_fused_ops()
    if (getenv("LLAMA_KV_ROWS_DISABLE")) {
        LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
    } else {
        cparams.auto_fkvr = cparams.kv_unified;
    }

    auto env_flag = [](const char * name) {
        const char * value = getenv(name);
        return value && atoi(value) != 0;
    };

    graph_reuse_disable = env_flag("LLAMA_GRAPH_REUSE_DISABLE");
    if (graph_reuse_disable) {
        LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
    }

    cparams.moe_random_routing = env_flag("LLAMA_MOE_RANDOM_ROUTING");
    if (cparams.moe_random_routing && hparams.n_expert > 0) {
        LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
    }

    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx / cparams.n_seq_max, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx = cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    } else if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        auto add_backend = [&](ggml_backend_dev_t dev) {
            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
            }
            backends.emplace_back(backend);
        };

        auto is_model_dev = [&](ggml_backend_dev_t dev) {
            return std::any_of(model.devices.begin(), model.devices.end(),
                    [&](const llama_device & cur) { return cur.dev == dev; });
        };

        // priority order: the devices of the model, those of ctx_other that hold tensors this context reads
        // (a shared KV cache), the accelerators (BLAS), the CPU
        for (const auto & dev : model.devices) {
            add_backend(dev.dev);
        }

        if (cparams.ctx_other) {
            for (const auto & dev : cparams.ctx_other->get_model().devices) {
                if (!is_model_dev(dev.dev)) {
                    add_backend(dev.dev);
                }
            }
        }

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                add_backend(dev);
            }
        }

        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto * fn = reg ? (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads") : nullptr;
            if (fn) {
                set_n_threads_fns.emplace_back(backend.get(), fn);
            }
        }

        set_abort_callback(params.abort_callback, params.abort_callback_data);

        if (output_reserve(params.n_seq_max) < params.n_seq_max) {
            throw std::runtime_error("failed to reserve initial output buffer");
        }

        LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name    (buf_output.get()),
                ggml_backend_buffer_get_size(buf_output.get()) / MiB);

        llama_memory_params params_mem = {};
        params_mem.type_k    = params.type_k;
        params_mem.type_v    = params.type_v;
        params_mem.swa_full  = params.swa_full;
        params_mem.ctx_type  = cparams.ctx_type;
        params_mem.mem_other = llama_get_memory(cparams.ctx_other);
        params_mem.no_alloc  = model.no_alloc();

        memory.reset(model.create_memory(params_mem, cparams));

        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        // the CPU backend computes in the host buffer of the first device, for faster transfers to it
        ggml_backend_buffer_type_t host_buft = model.devices.empty() ? nullptr : ggml_backend_dev_host_buffer_type(model.devices[0].dev);

        auto is_cpu = [](const ggml_backend_ptr & backend) {
            return ggml_backend_dev_type(ggml_backend_get_device(backend.get())) == GGML_BACKEND_DEVICE_TYPE_CPU;
        };

        for (auto & backend : backends) {
            backend_buft.push_back(is_cpu(backend) && host_buft ? host_buft : ggml_backend_get_default_buffer_type(backend.get()));
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // pipeline parallelism costs memory, so only where it helps: layers split over several devices
        // that all (the CPU aside) compute asynchronously with events; the MoE cache does not support it
        cparams.pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0 &&
            std::all_of(backends.begin(), backends.end(), [&](const ggml_backend_ptr & backend) {
                if (is_cpu(backend)) {
                    return true;
                }
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(ggml_backend_get_device(backend.get()), &props);
                return props.caps.async && props.caps.events;
            });

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn && ggml_is_quantized(params.type_v)) {
            throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
        }
    }

    // what get_sampled_candidates_ith() answers for a row without candidates
    sampling.token_ids_full_vocab.resize(model.vocab.n_tokens());
    for (size_t i = 0; i < sampling.token_ids_full_vocab.size(); ++i) {
        sampling.token_ids_full_vocab[i] = i;
    }
}

llama_context::~llama_context() {
    // pending async copies write to the output buffers
    synchronize();

    // ggml_opt allocates through the scheduler too, so the sizes are only comparable without training
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const char * name = ggml_backend_buft_name(backend_buft[i]);

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, name, size_act / MiB, size_exp / MiB);
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, name, size_act / MiB, size_exp / MiB);
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;

    // probes a graph of one token per sequence
    auto resolve = [&](llm_fused_op op, const char * name, bool & enabled) {
        if (!enabled) {
            return;
        }

        if (!graph_reserve(n_seqs, n_seqs, n_seqs, mctx, true)) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + name + " check");
        }

        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t     backend      = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend ? ggml_backend_get_device(backend) : nullptr;
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, name);
                enabled = false;
                return;
            }
        }

        LLAMA_LOG_INFO("%s: %s enabled\n", func, name);
    };

    if (cparams.auto_fa) {
        resolve(LLM_FUSED_OP_FLASH_ATTN, "Flash Attention", cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // without it, the attention reads the whole unified cache through a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, "Flash Attention over K/V rows", cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(LLM_FUSED_OP_DSV4_HC_PRE,  "fused DeepSeek V4 HC pre",  cparams.fused_dsv4_hc_pre);
        resolve(LLM_FUSED_OP_DSV4_HC_COMB, "fused DeepSeek V4 HC comb", cparams.fused_dsv4_hc_comb);
        resolve(LLM_FUSED_OP_DSV4_HC_POST, "fused DeepSeek V4 HC post", cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(LLM_FUSED_OP_TOP_K_MASK, "fused top-k mask", cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

void llama_context::sched_new(const sched_params & params) {
    const auto & cur = sched_params_cur;

    // a scheduler serves any graph of up to its max_nodes; keeping it keeps its buffers
    if (sched && params.parallel == cur.parallel && params.op_offload == cur.op_offload && params.max_nodes <= cur.max_nodes) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::reset_gf_res_prev() {
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs   = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({ max_nodes, cparams.pipeline_parallel, cparams.op_offload });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // a graph is never reserved without outputs: one per sequence is assumed
    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_seqs);

    resolve_fused_ops(mctx.get(), n_seqs);

    const bool     no_alloc     = model.no_alloc();
    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    struct graph_stats {
        int nodes;
        int splits;
        int inputs;
        int input_tensors;
    };

    auto stats_of = [&](ggml_cgraph * gf) -> graph_stats {
        return {
            ggml_graph_n_nodes(gf),
            ggml_backend_sched_get_n_splits(sched.get()),
            (int) get_gf_res_reserve()->inputs.size(),
            (int) n_input_tensors,
        };
    };

    // the prompt processing (pp) graph first, so that the buffers are allocated once
    auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), no_alloc, no_alloc ? backend_buf_exp_size.data() : nullptr);
    if (!gf && cparams.pipeline_parallel) {
        LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
        cparams.pipeline_parallel = false;
        sched_new({ max_nodes, false, cparams.op_offload });
        gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
    }
    if (!gf) {
        throw std::runtime_error("failed to allocate compute pp buffers");
    }

    const graph_stats pp = stats_of(gf);

    graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;

    // the token generation (tg) graph, for its statistics; training has none
    graph_stats tg = { pp.nodes, pp.splits, -1, -1 };
    if (!cparams.training) {
        gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }
        tg = stats_of(gf);
    }

    // the pp graph again, so that inference starts without a reallocation
    {
        // the inp_diag_decay tensor of these grows with n_seq_tokens^2: a single sequence is their worst case
        const bool single_seq = model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_MINIMAX_01;

        if (!graph_reserve(n_tokens, single_seq ? 1 : n_seqs, n_outputs_pp, mctx.get(), no_alloc)) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (!no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(backend_buft[i]),
                    backend_buf_exp_size[i] / MiB);
        }
    }

    {
        const bool diff = pp.nodes != tg.nodes || pp.splits != tg.splits || pp.inputs != tg.inputs || pp.input_tensors != tg.input_tensors;

        auto val = [diff](int v_pp, int v_tg) {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(pp.nodes,         tg.nodes).c_str(),
                val(pp.splits,        tg.splits).c_str(),
                val(pp.inputs,        tg.inputs).c_str(),
                val(pp.input_tensors, tg.input_tensors).c_str());
    }

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (ggml_time_us() - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // the computation counts as an eval for one queued token and as prompt processing for more
    // FIXME: single tokens evaluated without a synchronization in between count as prompt
    const int64_t t_compute_us = cparams.no_perf ? 0 : ggml_time_us() - t_compute_start_us;

    if (n_queued_tokens == 1) {
        t_eval_us += t_compute_us;
        n_eval++;
    } else if (n_queued_tokens > 1) {
        t_p_eval_us += t_compute_us;
        n_p_eval += n_queued_tokens;
    }

    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                return false;
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                return false;
        }

        // the update may compute with the scheduler, which invalidates the graphs kept for reuse
        reset_gf_res_prev();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // and the scheduler has to be reserved for the worst-case graph again
    const auto mctx = memory->init_full();
    if (!mctx) {
        throw std::runtime_error("failed to initialize memory context");
    }

    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    if (!graph_reserve(n_tokens, cparams.n_seq_max, std::min(n_tokens, cparams.n_outputs_max), mctx.get())) {
        LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

// output access

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j;

    if (i < 0) {
        // unsigned sum: an index before the first output wraps around and fails the range check below
        j = n_outputs + i;
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        j = output_ids[i];
    }

    if (j < 0) {
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

// the value of get(), or fallback after logging the exception it threw; fatal aborts in debug builds
template <typename T, typename F>
static T output_or(T fallback, bool fatal, const char * func, const char * what, int32_t i, F get) {
    try {
        return get();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid %s id %d, reason: %s\n", func, what, i, err.what());
#ifndef NDEBUG
        if (fatal) {
            GGML_ABORT("fatal error");
        }
#else
        GGML_UNUSED(fatal);
#endif
        return fallback;
    }
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    return output_or<float *>(nullptr, true, __func__, "logits", i, [&] {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }
        return logits.data + output_resolve_row(i)*model.vocab.n_tokens();
    });
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    return output_or<float *>(nullptr, true, __func__, "embeddings", i, [&] {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }
        return embd.data + output_resolve_row(i)*model.hparams.n_embd_out();
    });
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    const auto it = embd_seq.find(seq_id);
    return it == embd_seq.end() ? nullptr : it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    return output_or<float *>(nullptr, true, __func__, "nextn embeddings", i, [&] {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (cparams.embeddings_nextn_masked) {
            return embd_nextn.data + output_resolve_row(i)*n_embd;
        }

        // unmasked: a row for every token of the batch, at its batch index
        if (i < 0 || (size_t) (i + 1)*n_embd > embd_nextn.size) {
            throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
        }
        return embd_nextn.data + (size_t) i*n_embd;
    });
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token * llama_context::get_sampled_tokens() const {
    return sampling.sampled.data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    return output_or<llama_token>(LLAMA_TOKEN_NULL, false, __func__, "backend sampled token", idx, [&] {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    });
}

float * llama_context::sampled_row(const buffer_view<float> & rows, const std::vector<uint32_t> & counts, int32_t idx, const char * func, const char * what) {
    output_reorder();

    if (!rows.has_data()) {
        return nullptr;
    }

    return output_or<float *>(nullptr, false, func, what, idx, [&]() -> float * {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= counts.size() || counts[row] == 0) {
            return nullptr;
        }
        return rows.data + row*model.vocab.n_tokens();
    });
}

size_t llama_context::sampled_count(bool has_data, const std::vector<uint32_t> & counts, int32_t idx, const char * func, const char * what, size_t n_default) {
    output_reorder();

    if (!has_data) {
        return n_default;
    }

    return output_or<size_t>(0, false, func, what, idx, [&]() -> size_t {
        const int64_t row = output_resolve_row(idx);
        return (size_t) row < counts.size() ? counts[row] : 0;
    });
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    return sampled_row(sampling.probs, sampling.probs_count, idx, __func__, "backend sampled probs");
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    return sampled_row(sampling.logits, sampling.logits_count, idx, __func__, "backend sampled logits");
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception &) {
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    return sampled_count(sampling.candidates.has_data(), sampling.candidates_count, idx, __func__, "backend sampled candidates count", 0);
}

// without backend logits, the logits of the context are the candidates: the whole vocabulary
size_t llama_context::get_sampled_logits_count(int32_t idx) {
    return sampled_count(sampling.logits.has_data(), sampling.logits_count, idx, __func__, "backend sampled logits count", model.vocab.n_tokens());
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    return sampled_count(sampling.probs.has_data(), sampling.probs_count, idx, __func__, "backend sampled probs count", 0);
}

// settings

void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    threadpool       = nullptr;
    threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        auto * fn  = reg ? (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback") : nullptr;
        if (fn) {
            fn(backend.get(), abort_callback, abort_callback_data);
        }
    }
}

// The setters below that change the shape of the graph ask for a new reserve; set_causal_attn() does not,
// because the shapes must not depend on causal_attn: the graph is only rebuilt.

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    sched_need_reserve |= cparams.embeddings != value;

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    sched_need_reserve |= cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked;

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows, which only the unmasked extraction has
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // also when the value is unchanged: without it the draft acceptance drops to zero
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    sched_need_reserve |= cparams.embeddings_layer_inp_dev != value;

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    sched_need_reserve |= cparams.embeddings_nextn_dev != value;

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    sched_need_reserve |= cparams.ctx_state_src != ctx_src;

    cparams.ctx_state_src = ctx_src;

    return supports_state_row();
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

// device row buffers

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

// a graph of this context can only read a buffer that one of its backends supports, e.g. not that of another GPU
bool llama_context::backends_support_buffer_of(const ggml_tensor * t) const {
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    return std::any_of(backends.begin(), backends.end(),
            [&](const ggml_backend_ptr & backend) { return ggml_backend_supports_buft(backend.get(), buft); });
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the rows
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;

    return src && backends_support_buffer_of(src);
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // in place of the host state rows, so of their width
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;

    return src
        && src->ne[0] == (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)
        && backends_support_buffer_of(src);
}

void llama_context::device_rows::release() {
    tensor  = nullptr;
    dev     = nullptr;
    backend = nullptr;
    buf.reset();
    ctx.reset();
}

bool llama_context::device_rows::alloc(int64_t n_embd, int64_t n_rows, const char * name, ggml_backend_buffer_type_t buft) {
    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ctx.reset(ggml_init(params));

    tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, n_rows);
    ggml_set_name(tensor, name);

    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));

    return buf != nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    auto & rows = layer_inp;

    rows.release();

    const int64_t n_layer_inp = std::count(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), true);

    if (!cparams.embeddings_layer_inp_dev || n_layer_inp == 0) {
        return;
    }

    ggml_backend_dev_t dev = model.dev_output();

    if (!rows.alloc(n_layer_inp*model.hparams.n_embd, cparams.n_batch, "layer_inp_dev",
                dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type())) {
        // e.g. a large n_batch that does not fit next to the model
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        rows.release();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(rows.buf.get()), ggml_backend_buffer_get_size(rows.buf.get())/MiB, (int) n_layer_inp);

    rows.dev     = dev;
    rows.backend = dev ? backend_from_dev(dev) : nullptr;

    if (rows.backend && !rows.ev_written) {
        rows.ev_written.reset(ggml_backend_event_new(dev));
        rows.ev_read.reset(ggml_backend_event_new(dev));
        rows.read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto & rows = h_nextn;

    auto release = [&]() {
        rows.release();
        rows.written_recorded = false;
        rows.read_recorded    = false;
    };

    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        release();
        return false;
    };

    release();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    ggml_backend_dev_t dev     = model.dev_output();
    ggml_backend_t     backend = dev ? backend_from_dev(dev) : nullptr;

    rows.dev     = dev;
    rows.backend = backend;

    if (backend == nullptr) {
        return fail("no device backend for the model output");
    }

    if (!rows.alloc(model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max, "h_nextn_dev", ggml_backend_dev_buffer_type(dev))) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!rows.ev_written) {
        rows.ev_written.reset(ggml_backend_event_new(dev));
        rows.ev_read.reset(ggml_backend_event_new(dev));
    }
    if (!rows.ev_written || !rows.ev_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(rows.buf.get()), ggml_backend_buffer_get_size(rows.buf.get())/MiB);

    return true;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    const ggml_tensor * t = h_nextn.tensor;

    if (t == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > t->ne[1]) {
        return false;
    }

    if (h_nextn.written_recorded) {
        ggml_backend_event_synchronize(h_nextn.ev_written.get());
    } else {
        synchronize();
    }

    ggml_backend_tensor_get(t, out, row0*t->nb[1], n_rows*t->nb[1]);

    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    ggml_tensor * t = h_nextn.tensor;

    if (t == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > t->ne[1]) {
        return false;
    }

    // a reader may still be reading these rows
    if (h_nextn.read_recorded) {
        ggml_backend_event_synchronize(h_nextn.ev_read.get());
    }

    ggml_backend_tensor_set(t, data, row0*t->nb[1], n_rows*t->nb[1]);

    return true;
}

// samplers and adapters

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    auto & samplers = sampling.samplers;

    const bool had_sampler = samplers.count(seq_id) > 0;

    if (!sampler && !had_sampler) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
    } else if (can_offload) {
        sampler->iface->backend_init(sampler, ggml_backend_dev_buffer_type(model.dev_output()), cparams.n_outputs_max_per_seq);

        samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    } else if (sampler) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);
    }

    sched_need_reserve |= had_sampler;

    samplers.erase(seq_id);

    return sampler == nullptr;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras = std::make_unique<llama_adapter_loras>();

    for (size_t i = 0; i < n_adapters; ++i) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // an adapter with a zero scale is the same as none
    size_t n_active = 0;

    for (size_t i = 0; i < n_adapters; ++i) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_active++;

        const auto it = loras->find(adapters[i]);
        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    return n_active == loras->size();
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    sched_need_reserve = true;

    return cvec->apply(model, data, len, n_embd, il_start, il_end);
}

// encode / decode

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    ret = GGML_STATUS_FAILED;

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        return nullptr;
    }

    auto * res = get_gf_res_prev();

    // a graph is only reused when these parameters determine its whole topology
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        auto * gf = model.build_graph(gparams);
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
    }

    // FIXME: crashes for an input of the model that the graph does not use, as it is not allocated
    res->set_inputs(&ubatch);

    ret = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (ret != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, ret);
        return nullptr;
    }

    return res;
}

static int status_to_result(ggml_status status) {
    switch (status) {
        case GGML_STATUS_ABORTED:      return  2;
        case GGML_STATUS_ALLOC_FAILED: return -2;
        case GGML_STATUS_FAILED:       return -3;
        case GGML_STATUS_SUCCESS:      break;
    }
    GGML_ABORT("should not happen");
}

void llama_context::extract_rows(ggml_tensor * t, const buffer_view<float> & dst, size_t n_row, int64_t row0, int64_t n_rows) {
    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT((row0 + n_rows)*n_row <= dst.size);

    // from offset 0: the backends of a tensor split take no other source offset
    ggml_backend_tensor_get_async(backend, t, dst.data + row0*n_row, 0, n_rows*n_row*sizeof(float));
}

void llama_context::extract_embd(ggml_tensor * t_embd, const llama_ubatch & ubatch, int64_t row0) {
    // of the output, which is not the input size for the deepstack models
    size_t n_seq = model.hparams.n_embd_out();

    switch (cparams.pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            extract_rows(t_embd, embd, n_seq, row0, n_outputs);
            return;
        case LLAMA_POOLING_TYPE_MEAN:
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            break;
        case LLAMA_POOLING_TYPE_RANK:
            n_seq = model.hparams.n_cls_out;
            break;
        case LLAMA_POOLING_TYPE_UNSPECIFIED:
            GGML_ABORT("unknown pooling type");
    }

    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
    GGML_ASSERT(backend != nullptr);

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[s];

        auto & out = embd_seq[seq_id];
        out.resize(n_seq);
        ggml_backend_tensor_get_async(backend, t_embd, out.data(), n_seq*ubatch.seq_idx[seq_id]*sizeof(float), n_seq*sizeof(float));
    }
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    if (cparams.embeddings_layer_inp_dev) {
        return false;
    }

    const size_t n_embd = model.hparams.n_embd;

    bool extracted = false;

    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }

        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(ggml_nbytes(t) == n_tokens*n_embd*sizeof(float));

        extract_rows(t, embd_layer_inp[il], n_embd, token_offset, n_tokens);
        extracted = true;
    }

    return extracted;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // an encoder outputs all tokens; a decoder without memory (see decode()) the marked ones,
    // unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // non-causal attention needs the whole batch in one ubatch
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // pending async copies write to embd_seq
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    }

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    // encoder graphs are never causal
    const bool causal_attn_org = cparams.causal_attn;
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        return status_to_result(status);
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    if (logits.data && t_logits) {
        extract_rows(t_logits, logits, model.vocab.n_tokens(), 0, n_outputs);
    }

    if (embd.data && t_embd) {
        extract_embd(t_embd, ubatch, 0);
    }

    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        extract_rows(t_h_nextn, embd_nextn, hparams.n_embd_out(), 0, n_outputs);
    }

    // the decoder of T5 reads the encoder output and its sequence ids from host memory
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();
            cross.seq_ids_enc[i].insert(batch.seq_id[i], batch.seq_id[i] + batch.n_seq_id[i]);
        }
    }

    return 0;
}

// async copy of each tensor to its row of dst (row_offset + index, stride values wide), and of its size to counts
template <typename T>
static void copy_sampling_rows(
        const std::vector<ggml_tensor *> & tensors,
        const buffer_view<T> & dst,
        size_t stride,
        uint32_t row_offset,
        ggml_backend_sched_t sched,
        std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        ggml_tensor * t = tensors[i];
        if (t == nullptr) {
            continue;
        }

        const size_t row = row_offset + i;
        const size_t n   = ggml_nelements(t);

        GGML_ASSERT(ggml_is_contiguous(t) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n <= stride);
        GGML_ASSERT(row*stride + n <= dst.size);

        ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched, t), t, dst.data + row*stride, 0, ggml_nbytes(t));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n;
        }
    }
}

// whether an output of the ubatch belongs to a sequence that is not sampled on the backend
static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        for (int32_t j = 0; ubatch.output[i] && j < ubatch.n_seq_id[i]; ++j) {
            if (samplers.count(ubatch.seq_id[i][j]) == 0) {
                return true;
            }
        }
    }
    return false;
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    const int64_t n_vocab = model.vocab.n_tokens();

    // embeddings are computed for every token
    const bool output_all   = cparams.embeddings;
    // and non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    // the graph has n_outputs_max_per_seq sampler chains per sequence
    if (has_samplers) {
        std::vector<int32_t> n_seq_outputs(cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (const llama_seq_id seq_id : tok.seq_ids) {
                if (seq_id < 0 || (size_t) seq_id >= n_seq_outputs.size()) {
                    continue;
                }

                const int32_t n = ++n_seq_outputs[seq_id];
                if (n > (int32_t) cparams.n_outputs_max_per_seq && sampling.samplers.count(seq_id) > 0) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq, seq_id, n);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, model.vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all && n_outputs_all != n_tokens_all) {
        LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                __func__, n_outputs_all, n_tokens_all);
        return -1;
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // pending async copies write to embd_seq
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    memory_update(false);

    // a place in the memory for the batch, after one optimization of the memory if there is none
    llama_memory_context_ptr mctx;

    for (bool did_optimize = false; ; did_optimize = true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        const auto status = mctx->get_status();
        if (status == LLAMA_MEMORY_STATUS_SUCCESS) {
            break;
        }

        if (status == LLAMA_MEMORY_STATUS_NO_UPDATE) {
            LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, status);
            return -2;
        }

        if (status == LLAMA_MEMORY_STATUS_FAILED_COMPUTE) {
            LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, n_tokens_all);
            return -2;
        }

        if (did_optimize || !memory_update(true)) {
            LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, n_tokens_all);
            return 1;
        }

        LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, n_tokens_all);
    }

    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    }

    for (const auto & [seq_id, sampler] : sampling.samplers) {
        llama_sampler_backend_begin(sampler);
    }

    // the layer input rows that this batch reads from ctx_other have to be written, and those that
    // this context writes must not replace rows that its reader has not consumed
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        auto & rows = inject_src->layer_inp;

        inject_backend = rows.ev_written ? backend_from_dev(rows.dev) : nullptr;
        if (inject_backend) {
            // waited for on the host: a wait on the device stalls our queue for the whole batch of the
            // target, which runs into the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(rows.ev_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp.tensor && layer_inp.ev_read && layer_inp.read_recorded) {
        ggml_backend_event_wait(layer_inp.backend, layer_inp.ev_read.get());
    }

    // the same for the h_nextn rows and ctx_state_src
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        auto & rows = state_src->h_nextn;

        state_backend = backend_from_dev(rows.dev);
        if (rows.written_recorded) {
            ggml_backend_event_synchronize(rows.ev_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn.tensor != nullptr;
    if (write_h_nextn && h_nextn.read_recorded) {
        ggml_backend_event_wait(h_nextn.backend, h_nextn.ev_read.get());
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // the graph is built for this number
        n_outputs = n_outputs_all == n_tokens_all
            ? ubatch.n_tokens
            : ubatch.n_tokens - std::count(ubatch.output, ubatch.output + ubatch.n_tokens, 0);

        GGML_ASSERT(n_outputs_prev + n_outputs <= n_outputs_all);

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the memory keeps nothing of a ubatch that failed or was aborted: its positions and all after them go
            std::map<llama_seq_id, llama_pos> pos_min;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                auto & p = pos_min.try_emplace(ubatch.seq_id[i][0], ubatch.pos[i]).first->second;
                p = std::min(p, ubatch.pos[i]);
            }

            for (const auto & [seq_id, pos] : pos_min) {
                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, seq_id, pos);

                memory->seq_rm(seq_id, pos, -1);
            }

            return status_to_result(status);
        }

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()    : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            extract_rows(t_logits, logits, n_vocab, n_outputs_prev, n_outputs);
        }

        if (embd.data && t_embd && n_outputs > 0) {
            extract_embd(t_embd, ubatch, n_outputs_prev);
        }

        // the layer inputs and the unmasked nextn rows have a row per token, in ubatch order:
        // output_reorder() needs the batch index of each
        bool per_token_rows = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // the nextn rows only exist per token (pooling type NONE), and the device buffer replaces the host copy
        {
            const bool    masked = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs      : (int64_t) ubatch.n_tokens;
            const int64_t row0   = masked ? n_outputs_prev : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                extract_rows(t_h_nextn, embd_nextn, hparams.n_embd_out(), row0, n_rows);
                per_token_rows = per_token_rows || !masked;
            }
        }

        if (per_token_rows) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);

            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            copy_sampling_rows(res->t_sampled,        sampling.sampled,    1,       n_outputs_prev, sched.get());
            copy_sampling_rows(res->t_sampled_logits, sampling.logits,     n_vocab, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_sampling_rows(res->t_sampled_probs,  sampling.probs,      n_vocab, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_sampling_rows(res->t_candidates,     sampling.candidates, n_vocab, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp.tensor && layer_inp.ev_written) {
        ggml_backend_event_record(layer_inp.ev_written.get(), layer_inp.backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(h_nextn.ev_written.get(), h_nextn.backend);
        h_nextn.written_recorded = true;
    }

    // tells the writer of the rows that this batch has read them
    auto record_read = [&](device_rows & rows, ggml_backend_t backend) {
        if (backend) {
            ggml_backend_event_record(rows.ev_read.get(), backend);
            rows.read_recorded = true;
        } else {
            synchronize();
        }
    };
    if (state_src) {
        record_read(state_src->h_nextn, state_backend);
    }
    if (inject_src) {
        record_read(inject_src->layer_inp, inject_backend);
    }

    // of the whole batch from here on, for the output getters
    n_outputs = n_outputs_all;

    if (n_outputs > 0) {
        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        bool in_place = true;
        for (uint32_t i = 0; i < n_outputs; ++i) {
            output_ids[out_ids[i]] = i;
            in_place = in_place && out_ids[i] == (int32_t) i;
        }

        // The output rows are in the order the ubatches took the tokens (which matters for the recurrent models);
        // the getters answer in batch order. A selection sort gives few row swaps, which output_reorder() applies
        // when the outputs are read.
        if (!in_place && n_outputs > 1) {
            for (uint32_t i = 0; i + 1 < n_outputs; ++i) {
                const uint32_t j_min = std::min_element(out_ids.begin() + i, out_ids.end()) - out_ids.begin();
                if (j_min != i) {
                    std::swap(out_ids[i], out_ids[j_min]);
                    output_swaps.push_back({ i, j_min });
                }
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    return 0;
}

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

// output buffers

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;

    const size_t n_rows = std::max<int64_t>(n_outputs, n_seq_max());

    const size_t n_batch    = cparams.n_batch;
    const size_t n_vocab    = model.vocab.n_tokens();
    const size_t n_embd_out = hparams.n_embd_out();

    // T5 has both, for its encoder and its decoder
    const bool is_t5        = model.arch == LLM_ARCH_T5;
    const bool has_logits   = !cparams.embeddings || graph_has_logits || is_t5;
    const bool has_embd     = cparams.embeddings || is_t5;
    const bool has_nextn    = cparams.embeddings_nextn;
    const bool has_sampling = !sampling.samplers.empty();

    // values of each view; the unmasked nextn rows and the layer inputs have a row per token of the batch
    const size_t n_logits    = has_logits   ? n_vocab*n_rows    : 0;
    const size_t n_embd_rows = has_embd     ? n_embd_out*n_rows : 0;
    const size_t n_nextn     = has_nextn    ? n_embd_out*(cparams.embeddings_nextn_masked ? n_rows : n_batch) : 0;
    const size_t n_layer_inp = cparams.embeddings_layer_inp_dev ? 0 : hparams.n_embd*n_batch;
    const size_t n_sampling  = has_sampling ? n_vocab*n_rows    : 0; // of the logits, the probs and the candidates
    const size_t n_sampled   = has_sampling ? n_rows            : 0;

    const size_t n_layers_inp = std::count(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), true);

    if (output_ids.empty()) {
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (n_logits + n_embd_rows + n_nextn + n_layers_inp*n_layer_inp + 2*n_sampling)*sizeof(float) +
        (n_sampled + n_sampling)*sizeof(llama_token);

    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / MiB, new_size / MiB);
#endif
            synchronize();

            buf_output  = nullptr;
            logits      = {nullptr, 0};
            embd        = {nullptr, 0};
            embd_nextn  = {nullptr, 0};
            std::fill(embd_layer_inp.begin(), embd_layer_inp.end(), buffer_view<float>{nullptr, 0});
        }

        // the host buffer of the device that holds the output tensor, for faster transfers from it
        auto * output_dev = model.dev_output();
        auto * buft       = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;

        buf_output.reset(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / MiB);
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    uint8_t * ptr = (uint8_t *) ggml_backend_buffer_get_base(buf_output.get());

    auto place = [&](auto & view, size_t n, bool enabled) {
        using T = std::remove_reference_t<decltype(*view.data)>;
        view = { enabled ? (T *) ptr : nullptr, n };
        ptr += n*sizeof(T);
    };

    place(logits,     n_logits,    has_logits);
    place(embd,       n_embd_rows, has_embd);
    place(embd_nextn, n_nextn,     has_nextn);

    for (size_t il = 0; il < embd_layer_inp.size(); ++il) {
        const bool enabled = cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev;
        place(embd_layer_inp[il], enabled ? n_layer_inp : 0, enabled);
    }

    place(sampling.logits,     n_sampling, has_sampling);
    place(sampling.probs,      n_sampling, has_sampling);
    place(sampling.sampled,    n_sampled,  has_sampling);
    place(sampling.candidates, n_sampling, has_sampling);

    sampling.logits_count    .assign(n_sampled, 0);
    sampling.probs_count     .assign(n_sampled, 0);
    sampling.candidates_count.assign(n_sampled, 0);

    std::fill_n(sampling.sampled.data, n_sampled, LLAMA_TOKEN_NULL);

    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_rows <= cparams.n_outputs_max);

    return n_rows;
}

template <typename T>
static void swap_rows(const buffer_view<T> & rows, size_t n_row, size_t i0, size_t i1) {
    if (rows.size > 0) {
        std::swap_ranges(rows.data + i0*n_row, rows.data + (i0 + 1)*n_row, rows.data + i1*n_row);
    }
}

void llama_context::output_reorder() {
    const size_t n_vocab    = model.vocab.n_tokens();
    const size_t n_embd     = model.hparams.n_embd;
    const size_t n_embd_out = model.hparams.n_embd_out();

    const bool nextn_masked = cparams.embeddings_nextn_masked;

    for (const auto & [i0, i1] : output_swaps) {
        swap_rows(logits, n_vocab,    i0, i1);
        swap_rows(embd,   n_embd_out, i0, i1);

        if (nextn_masked) {
            swap_rows(embd_nextn, n_embd_out, i0, i1);
        }

        if (!sampling.samplers.empty()) {
            swap_rows(sampling.logits,     n_vocab, i0, i1);
            swap_rows(sampling.probs,      n_vocab, i0, i1);
            swap_rows(sampling.candidates, n_vocab, i0, i1);
            swap_rows(sampling.sampled,    1,       i0, i1);

            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // the rows per token: row i holds the token of batch index idxs[i], which is moved to its place
    auto & idxs = embd_batch_idxs;

    for (size_t i = 0; i < idxs.size(); ++i) {
        while (idxs[i] != (int32_t) i) {
            const int32_t j = idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < idxs.size());

            if (embd_nextn.has_data() && !nextn_masked) {
                swap_rows(embd_nextn, n_embd_out, i, j);
            }
            for (const auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    swap_rows(layer, n_embd, i, j);
                }
            }

            std::swap(idxs[i], idxs[j]);
        }
    }

    idxs.clear();
}

// graph

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());

    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // a cache lookup per MoE layer and a second expert path for the CPU share, up to ~16 tensors per layer,
    // more than the estimate per tensor covers for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a chain per output of the sequence
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    return cparams.training ? res*4 : res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return gf_res_reserve.get();
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// Gives each token of a reserve ubatch its sequence and marks n_outputs tokens as outputs: first those of the
// sequences with a sampler, up to the outputs that a sampler takes, then the other sequences in turn.
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &ubatch.seq_id_unq[i/n_seq_tokens];
    }

    uint32_t n_left = n_outputs;

    auto mark = [&](uint32_t s, uint32_t t) {
        ubatch.output[s*n_seq_tokens + t] = true;
        --n_left;
    };

    for (const auto & [seq_id, sampler] : samplers) {
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }
        for (uint32_t t = 0; t < std::min(n_seq_tokens, n_outputs_max_per_seq) && n_left > 0; ++t) {
            mark(seq_id, t);
        }
    }

    for (uint32_t t = 0; t < n_seq_tokens && n_left > 0; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_left > 0; ++s) {
            if (samplers.count(s) == 0) {
                mark(s, t);
            }
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs;
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // which invalidates the graphs kept for reuse
    ggml_backend_sched_reset(sched.get());
    reset_gf_res_prev();

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto n_outputs_org = this->n_outputs;
    this->n_outputs = n_outputs;

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = n_outputs_org;

    // before the graph is scheduled: the copies between backends break the chains that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    n_input_tensors = llama_graph_n_input_tensors(gf);

    if (!split_only) {
        if (!ggml_backend_sched_reserve(sched.get(), gf)) {
            GGML_ASSERT(!sizes);
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            return nullptr;
        }
    } else if (sizes) {
        ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
    } else {
        ggml_backend_sched_split_graph(sched.get(), gf);
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    llm_graph_params p;

    p.model         = &model;
    p.cparams       = cparams;
    p.ubatch        = ubatch;
    p.gtype         = gtype;
    p.sched         = sched.get();
    p.backend_cpu   = backend_cpu;
    p.cvec          = cvec.get();
    p.loras         = loras.get();
    p.mctx          = mctx;
    p.cross         = &cross;
    p.moe_cache     = moe_cache.get();
    p.layer_inp_dev = layer_inp.tensor;
    p.layer_inp_src = supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    p.h_nextn_dev   = cparams.embeddings_nextn_dev ? h_nextn.tensor : nullptr;
    p.h_nextn_src   = supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    p.w_scales      = &model.w_scales;
    p.samplers      = sampling.samplers;
    p.n_outputs     = n_outputs;
    p.cb            = graph_get_cb();
    p.res           = res;

    return p;
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // a reallocation is expected when the backend assignment changed
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    ++(graph_size_changed ? lctx->n_reallocs_diff : lctx->n_reallocs_same);

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    const int         n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp        = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    for (const auto & [backend, set_n_threads_fn] : set_n_threads_fns) {
        set_n_threads_fn(backend, n_threads);
    }

    copy_experts.reset();

    const auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // no polling while the other backends finish
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto & lctx  = *static_cast<llama_context *>(user_data);
    auto * cache = lctx.moe_cache.get();

    if (cache && cache->copy(backend, src, dst, graph)) {
        return true;
    }

    // only the weights of a MUL_MAT_ID that starts the split: its ids are computed before the split runs
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // the later passes of the loop select other experts from the same device copy
    if (lctx.model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    auto & st = lctx.copy_experts;

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[(i1*ids->nb[1] + i0*ids->nb[0])/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // uploads the experts [first, end) from host memory, with extra bytes after them
    auto upload = [&](int64_t first, int64_t end, size_t extra) {
        const size_t offset = first*expert_size;
        const size_t size   = (end - first)*expert_size + extra;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }
    };

    // each run [first, last] of used experts in one transfer, except for the experts that the MoE cache
    // copies from device memory
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }

        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        int64_t next = first; // first expert that is not copied yet
        for (int64_t e = first; e <= last && cache; ) {
            const int64_t n = cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            upload(next, e, 0);
            e   += n;
            next = e;
        }

        // with the start of the next expert, so that the padding of the last one holds no NaN (the MMQ of CUDA reads it)
        upload(next, last + 1, last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0);

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [this](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // The scheduler may give the norm to the backend of the previous layer and the last op of a layer to
        // that of the next one, which adds transfers: both are pinned to the backend of their layer.
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (il == -1 || !(ubatch.n_tokens < 32 || full_offload) || (strcmp(name, "norm") != 0 && strcmp(name, "l_last") != 0)) {
            return;
        }

        const auto dev_layer = model.dev_layer(il);
        for (const auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == dev_layer && ggml_backend_supports_op(backend.get(), cur)) {
                ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
            }
        }
    };
}

// state save/load

namespace {

// counts the bytes of a state; skip_tensors: without the tensor data, which a state kept on the device does not hold
class io_size : public llama_io_write_i {
public:
    io_size(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void *, size_t size) override {
        n += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t size) override {
        n += skip_tensors ? 0 : size;
    }

    size_t n_bytes() override {
        return n;
    }

private:
    const bool skip_tensors;

    size_t n = 0;
};

class io_file : public llama_io_write_i, public llama_io_read_i {
public:
    io_file(llama_file * file) : file(file) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        n += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        tmp.resize(size);
        ggml_backend_tensor_get(tensor, tmp.data(), offset, size);
        write(tmp.data(), size);
    }

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        n += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        tmp.resize(size);
        read(tmp.data(), size);
        ggml_backend_tensor_set(tensor, tmp.data(), offset, size);
    }

    size_t n_bytes() override {
        return n;
    }

private:
    llama_file * file;
    size_t n = 0;
    std::vector<uint8_t> tmp;
};

// A state in a host buffer, to write or to read. The tensor ranges are collected and transferred by the
// destructor of the subclass, all at once.
class io_buffer : public llama_io_write_i, public llama_io_read_i {
public:
    // the buffer is only written through write()
    io_buffer(const uint8_t * buf, size_t size) : buf(buf), size(size) {}

    void write(const void * src, size_t n) override {
        memcpy(const_cast<uint8_t *>(advance(n)), src, n);
    }

    void read(void * dst, size_t n) override {
        memcpy(dst, advance(n), n);
    }

    void discard() override {
        tensors.clear();
        offsets.clear();
        sizes.clear();
        data_offsets.clear();
    }

    size_t n_bytes() override {
        return pos;
    }

protected:
    const uint8_t * advance(size_t n) {
        if (n > size - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        pos += n;
        return buf + pos - n;
    }

    void defer(ggml_tensor * tensor, size_t offset, size_t n, size_t data_offset) {
        tensors.push_back(tensor);
        offsets.push_back(offset);
        sizes.push_back(n);
        data_offsets.push_back(data_offset);
    }

    const uint8_t * buf;
    size_t size;
    size_t pos = 0;

    // the collected ranges: offset and size in the tensor, offset of the data in the buffer
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t>        offsets;
    std::vector<size_t>        sizes;
    std::vector<size_t>        data_offsets;
};

// the tensor data is part of the buffer
class io_host : public io_buffer {
public:
    io_host(const uint8_t * buf, size_t size, bool writing) : io_buffer(buf, size), writing(writing) {}

    ~io_host() {
        if (tensors.empty()) {
            return;
        }
        if (writing) {
            ggml_backend_tensor_get_n(tensors.data(), const_cast<uint8_t *>(buf), offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        } else {
            ggml_backend_tensor_set_n(tensors.data(), buf, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        defer(tensor, offset, n, advance(n) - buf);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        defer(tensor, offset, n, advance(n) - buf);
    }

private:
    const bool writing;
};

// The tensor data stays on the device, in the copies that mbufs holds per buffer type; the buffer has the rest.
class io_device : public io_buffer {
public:
    io_device(const uint8_t * buf, size_t size, llama_memory_buffers & mbufs, bool writing)
        : io_buffer(buf, size), mbufs(mbufs), writing(writing) {}

    ~io_device() {
        if (writing) {
            store();
        } else {
            restore();

            // the buffer was read to its end
            GGML_ASSERT(pos == size);
        }
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        defer(tensor, offset, n, 0);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        defer(tensor, offset, n, 0);
    }

    void discard() override {
        io_buffer::discard();
        pos = size;
    }

private:
    static ggml_tensor * view_bytes(ggml_context * ctx, ggml_tensor * t, size_t n, size_t offset) {
        GGML_ASSERT(n % ggml_type_size(t->type) == 0);
        return ggml_view_1d(ctx, t, n/ggml_type_size(t->type)*ggml_blck_size(t->type), offset);
    }

    // The collected ranges by buffer type, each as a 1d view in org. With copies, cpy gets a new tensor
    // of the size of each view and the views are left for the allocation to initialize.
    llama_memory_buffers group(bool copies) const {
        auto buft_of = [](const ggml_tensor * t) { return ggml_backend_buffer_get_type(t->buffer); };

        llama_memory_buffers res;

        for (size_t i = 0; i < tensors.size(); ++i) {
            auto & mbuf = res[buft_of(tensors[i])];
            mbuf.n_tensors++;
            mbuf.total_size += sizes[i];
        }

        for (auto & [buft, mbuf] : res) {
            ggml_init_params params = { (copies ? 2 : 1)*mbuf.n_tensors*ggml_tensor_overhead(), nullptr, true };
            mbuf.ctx.reset(ggml_init(params));
        }

        for (size_t i = 0; i < tensors.size(); ++i) {
            auto & mbuf = res[buft_of(tensors[i])];

            ggml_tensor * view = view_bytes(mbuf.ctx.get(), tensors[i], sizes[i], offsets[i]);
            mbuf.org.push_back(view);

            if (copies) {
                mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), view->type, view->ne[0]));
            } else {
                ggml_backend_view_init(view);
            }
        }

        return res;
    }

    void store() {
        for (auto & [buft, mbuf] : group(true)) {
            auto & cur = mbufs[buft];

            // the copies of the last store are written again when they are of the same ranges
            bool same = cur.buf && cur.org.size() == mbuf.org.size() && cur.total_size == mbuf.total_size;
            for (size_t i = 0; same && i < cur.org.size(); ++i) {
                same = ggml_are_same_shape(cur.org[i], mbuf.org[i])
                    && cur.org[i]->view_src  == mbuf.org[i]->view_src
                    && cur.org[i]->view_offs == mbuf.org[i]->view_offs;
            }

            if (!same) {
                // a buffer of the same size is kept for the new tensors
                ggml_backend_buffer_ptr buf_kept;
                if (cur.buf && cur.total_size == mbuf.total_size) {
                    buf_kept = std::move(cur.buf);
                }

                cur = std::move(mbuf);

                if (buf_kept) {
                    ggml_tallocr talloc = ggml_tallocr_new(buf_kept.get());

                    for (size_t i = 0; i < cur.org.size(); ++i) {
                        ggml_backend_view_init(cur.org[i]);
                        ggml_tallocr_alloc(&talloc, cur.cpy[i]);
                    }

                    cur.buf = std::move(buf_kept);
                } else {
                    cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", "~llama_io_write_device", ggml_backend_buft_name(buft), cur.total_size/MiB);
                }
            }

            ggml_backend_tensor_copy_n(cur.org.data(), cur.cpy.data(), cur.org.size());
        }
    }

    void restore() {
        for (auto & [buft, mbuf] : group(false)) {
            const auto & cur = mbufs.at(buft);

            if (!cur.buf || cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", "~llama_io_read_device");
            }

            // The store and the restore go over the same bytes in the same order, but may cut them into
            // tensors differently, also with the same number of tensors.
            bool same = cur.n_tensors == mbuf.n_tensors;
            for (size_t i = 0; same && i < cur.org.size(); ++i) {
                same = ggml_nbytes(cur.cpy[i]) == ggml_nbytes(mbuf.org[i]);
            }

            if (same) {
                ggml_backend_tensor_copy_n(cur.cpy.data(), mbuf.org.data(), cur.cpy.size());
                continue;
            }

            // otherwise each copy is of the longest range that is in one tensor on both sides
            ggml_init_params params = { 2*(cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));

            std::vector<ggml_tensor *> srcs;
            std::vector<ggml_tensor *> dsts;

            size_t i_src   = 0; // current tensors
            size_t i_dst   = 0;
            size_t off_src = 0; // bytes done of them
            size_t off_dst = 0;

            for (size_t done = 0; done < cur.total_size; ) {
                ggml_tensor * src = cur.cpy[i_src];
                ggml_tensor * dst = mbuf.org[i_dst];

                const size_t n = std::min(ggml_nbytes(src) - off_src, ggml_nbytes(dst) - off_dst);

                srcs.push_back(view_bytes(ctx.get(), src, n, off_src));
                dsts.push_back(view_bytes(ctx.get(), dst, n, off_dst));
                ggml_backend_view_init(srcs.back());
                ggml_backend_view_init(dsts.back());

                done    += n;
                off_src += n;
                off_dst += n;

                if (off_src == ggml_nbytes(src)) {
                    off_src = 0;
                    ++i_src;
                }
                if (off_dst == ggml_nbytes(dst)) {
                    off_dst = 0;
                    ++i_dst;
                }
            }

            // what is left is empty
            for (; i_src < cur.cpy.size(); ++i_src) {
                GGML_ASSERT(ggml_nbytes(cur.cpy[i_src]) == 0);
            }
            for (; i_dst < mbuf.org.size(); ++i_dst) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i_dst]) == 0);
            }

            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), srcs.size());
        }
    }

    llama_memory_buffers & mbufs;
    const bool writing;
};

// precedes the state of a sequence in a buffer, followed by the sequence id
constexpr uint32_t STATE_SEQ_BUFFER_MAGIC = 0xaf143cd8;

void read_seq_header(llama_io_read_i & io, llama_seq_id & seq_id) {
    uint32_t magic;
    io.read(&magic, sizeof(magic));
    if (magic != STATE_SEQ_BUFFER_MAGIC) {
        throw std::runtime_error("wrong sequence state magic");
    }

    io.read(&seq_id, sizeof(seq_id));
}

} // namespace

size_t llama_context::state_get_size() {
    io_size io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    io_host io(dst, size, true);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    io_host io(src, size, false);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    io_size io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&STATE_SEQ_BUFFER_MAGIC, sizeof(STATE_SEQ_BUFFER_MAGIC));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<io_device>(dst, size, mem_storage[seq_id], true);
    } else {
        io = std::make_unique<io_host>(dst, size, true);
    }

    try {
        io->write(&STATE_SEQ_BUFFER_MAGIC, sizeof(STATE_SEQ_BUFFER_MAGIC));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<io_host>(src, size, false);

    try {
        llama_seq_id seq_id_src;

        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // the tensor data is in the device copies of the sequence that the state was taken of
            read_seq_header(*io, seq_id_src);

            const auto it = mem_storage.find(seq_id_src);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_src));
            }

            io = std::make_unique<io_device>(src, size, it->second, false);
        }

        read_seq_header(*io, seq_id_src);

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

// the header of a state file and its tokens are: magic, version, token count, tokens

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    const uint32_t magic   = file.read_u32();
    const uint32_t version = file.read_u32();

    if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
        LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
        return false;
    }

    const uint32_t n_token_count = file.read_u32();

    if (n_token_count > n_token_capacity) {
        LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
        return false;
    }

    file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
    *n_token_count_out = n_token_count;

    const size_t n_state = file.size() - file.tell();

    io_file io(&file);
    const size_t n_read = state_read_data(io);

    if (n_read != n_state) {
        LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state, n_read);
        return false;
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    io_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    const uint32_t magic   = file.read_u32();
    const uint32_t version = file.read_u32();

    if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
        LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
        return 0;
    }

    const uint32_t n_token_count = file.read_u32();

    // without a place for the tokens, only their number is answered
    if (tokens_out == nullptr) {
        const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
        if (n_token_count > n_token_max) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
            return 0;
        }

        *n_token_count_out = n_token_count;
        return file.tell();
    }

    if (n_token_count > n_token_capacity) {
        LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
        return 0;
    }

    file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
    *n_token_count_out = n_token_count;

    const size_t n_state = file.size() - file.tell();

    io_file io(&file);
    const size_t n_read = state_seq_read_data(io, seq_id, 0);
    if (!n_read) {
        LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
        return 0;
    }
    GGML_ASSERT(n_read <= n_state);
    GGML_ASSERT(n_read + sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count == file.tell());

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    io_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);
    io.write_string(llm_arch_name(model.arch));

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

    const std::string arch_cur = llm_arch_name(model.arch);

    std::string arch;
    io.read_string(arch);
    if (arch != arch_cur) {
        throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch.c_str(), arch_cur.c_str()));
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);
        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

// perf

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

// the reallocation counters are for the lifetime of the context
void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    llama_memory_breakdown res;

    for (const auto & [buft, size] : model.memory_breakdown()) {
        res[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            res[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            res[buft].context += size;
        }
    }

    // a model without allocations has the sizes of the reserve instead of buffers
    for (size_t i = 0; i < backends.size(); ++i) {
        ggml_backend_t backend = backends[i].get();

        res[ggml_backend_sched_get_buffer_type(sched.get(), backend)].compute +=
            model.no_alloc() ? backend_buf_exp_size[i] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
    }

    return res;
}

// training

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);

    auto & n_ctx_train = model->hparams.n_ctx_train;

    n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();

    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx_train);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch     % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // no gradient flows through the KV cache: the training graph attends to the K and V of the ubatch itself
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    // FIXME: the token embeddings and the rope frequencies are not trained
    auto set_param = [&](ggml_tensor * tensor) {
        if (tensor && tensor->type == GGML_TYPE_F32 &&
                lopt_params.param_filter(tensor, lopt_params.param_filter_ud) &&
                strcmp(tensor->name, "token_embd.weight") != 0 &&
                strcmp(tensor->name, "rope_freqs.weight") != 0) {
            ggml_set_param(tensor);
        }
    };

    for (ggml_tensor * tensor : {
            model->type_embd, model->pos_embd, model->tok_norm, model->tok_norm_b,
            model->output_norm, model->output_norm_b, model->output, model->output_b, model->output_norm_enc,
            model->cls, model->cls_b, model->cls_out, model->cls_out_b, model->cls_norm }) {
        set_param(tensor);
    }

    // a layer is nothing but tensor pointers
    for (llama_layer & layer : model->layers) {
        auto ** tensors = reinterpret_cast<ggml_tensor **>(&layer);
        for (size_t i = 0; i < sizeof(layer)/sizeof(ggml_tensor *); ++i) {
            set_param(tensors[i]);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);

    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t i = 0; i < n_batch; ++i) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + i;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        if (output_reserve(n_tokens_all) < n_tokens_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_tokens_all);
            GGML_ABORT("TODO: handle this error");
        }

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer allocates the graph outside of the scheduler: the next decode cannot reuse it
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            const size_t size_gf = ggml_graph_size(gf);

            ggml_init_params params = {
                4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true),
                nullptr,
                true,
            };
            ggml_context_ptr ctx_compute_opt(ggml_init(params));

            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt.get(), gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);

            ggml_tensor * labels = ggml_opt_labels(opt_ctx);
            GGML_ASSERT(labels->ne[1] == n_ubatch);
            ggml_set_zero(labels);

            const float one = 1.0f;
            for (uint32_t i = 0; i < n_ubatch; ++i) {
                const llama_token label = labels_sparse[pos_ctx + pos_batch + i];
                GGML_ASSERT(label < labels->ne[0]);
                ggml_backend_tensor_set(labels, &one, (i*labels->ne[0] + label)*sizeof(float), sizeof(float));
            }

            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token> tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    // the data [first, last): the training split, then the evaluation split
    auto run = [&](int64_t first, int64_t last, bool train, ggml_opt_result_t result, ggml_opt_epoch_callback callback) {
        const int64_t t_loop_start = ggml_time_us();

        for (int64_t idata = first; idata < last; ++idata) {
            ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
            opt_epoch_iter(dataset, result, tokens, labels_sparse, batch,
                callback, train, (idata - first)*ubatch_per_ctx, (last - first)*ubatch_per_ctx, t_loop_start);
        }
    };

    run(0,           idata_split, true,  result_train, callback_train);
    run(idata_split, ndata,       false, result_eval,  callback_eval);
}

llama_context_params llama_context_default_params() {
    llama_context_params p = {};

    p.n_ctx                 = 512;
    p.n_batch               = 2048;
    p.n_ubatch              = 512;
    p.n_seq_max             = 1;
    p.n_outputs_max_per_seq = 1;
    p.n_threads             = GGML_DEFAULT_N_THREADS; // TODO: better default
    p.n_threads_batch       = GGML_DEFAULT_N_THREADS;
    p.ctx_type              = LLAMA_CONTEXT_TYPE_DEFAULT;
    p.rope_scaling_type     = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
    p.pooling_type          = LLAMA_POOLING_TYPE_UNSPECIFIED;
    p.attention_type        = LLAMA_ATTENTION_TYPE_UNSPECIFIED;
    p.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_AUTO;
    p.yarn_ext_factor       = -1.0f;
    p.yarn_attn_factor      = -1.0f;
    p.yarn_beta_fast        = -1.0f;
    p.yarn_beta_slow        = -1.0f;
    p.type_k                = GGML_TYPE_F16;
    p.type_v                = GGML_TYPE_F16;
    p.offload_kqv           = true;
    p.no_perf               = true;
    p.op_offload            = true;
    p.swa_full              = true;

    return p;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    const auto & hparams = model->hparams;
    const auto   arch    = model->arch;

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    auto & flash_attn = params.flash_attn_type;

    if (flash_attn != LLAMA_FLASH_ATTN_TYPE_DISABLED && arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (flash_attn == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (flash_attn != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    const bool is_dsv4 = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

    if ((hparams.is_mla() || is_dsv4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3) {
        // these read the cache themselves, without the shared attention helpers that apply the scales
        bool supported = !hparams.is_mla() && !is_dsv4;
        switch (arch) {
            case LLM_ARCH_DEEPSEEK32:
            case LLM_ARCH_GLM_DSA:
            case LLM_ARCH_GLM5_NEXT:
            case LLM_ARCH_DOTS3NOTE:
            case LLM_ARCH_MISTRAL_LARGE4:
            case LLM_ARCH_HY_V4:
            case LLM_ARCH_MINIMAX_M3:
            case LLM_ARCH_QWEN4EXP:
            case LLM_ARCH_DFLASH:
                supported = false;
                break;
            default:
                break;
        }

        if (!supported) {
            LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(arch));
            return nullptr;
        }

        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (!hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && flash_attn != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (flash_attn == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
        flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    // with flash attention, the blocks of a quantized cache type have to divide the head size
    if (flash_attn != LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        for (const bool is_k : { true, false }) {
            const ggml_type type = is_k ? params.type_k : params.type_v;
            if (!ggml_is_quantized(type)) {
                continue;
            }

            const uint32_t blck_size = ggml_blck_size(type);
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                const uint32_t n_embd_head = is_k ? hparams.n_embd_head_k(il) : hparams.n_embd_head_v(il);
                if (n_embd_head % blck_size != 0) {
                    LLAMA_LOG_ERROR("%s: %c cache type %s with block size %u does not divide n_embd_head_%c=%u\n",
                        __func__, is_k ? 'K' : 'V', ggml_type_name(type), blck_size, is_k ? 'k' : 'v', n_embd_head);
                    return nullptr;
                }
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != hparams.pooling_type) {
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       hparams.pooling_type, params.pooling_type);
    }

    // with a router layer, n_layer_nextn counts that layer and not MTP layers
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (hparams.n_layer_nextn == 0 || hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx ? ctx->get_memory() : nullptr;
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    // of the backend sampler of the sequence, if it has one
    float * res = ctx->get_sampled_logits_ith(i);
    return res ? res : ctx->get_logits_ith(i);
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();
    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();
    return ctx->get_embeddings_layer_inp(lid);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_candidates_count(i);
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_logits_count(i);
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_sampled_probs_count(i);
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto * memory = ctx->get_memory();
    const llama_memory_context_ptr mctx = memory ? memory->init_full() : nullptr;
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    return ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end) ? 0 : -1;
}

// memory: a context without memory has no positions

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (mem) {
        mem->clear(data);
    }
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    return !mem || mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (mem) {
        mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (mem) {
        mem->seq_keep(seq_id);
    }
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (mem) {
        mem->seq_add(seq_id, p0, p1, delta);
    }
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (mem) {
        mem->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    return mem ? mem->seq_pos_min(seq_id) : -1;
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    return mem ? mem->seq_pos_max(seq_id) : -1;
}

bool llama_memory_can_shift(llama_memory_t mem) {
    return mem && mem->get_can_shift();
}

// state

size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();
    return ctx->state_get_data(dst, size);
}

size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();
    return ctx->state_set_data(src, size);
}

// what() failed for the file functions below, which answer fallback then
template <typename T, typename F>
static T state_file_op(llama_context * ctx, const char * func, const char * what, T fallback, F op) {
    ctx->synchronize();

    try {
        return op();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error %s file: %s\n", func, what, err.what());
        return fallback;
    }
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return state_file_op(ctx, __func__, "loading session", false, [&] {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    });
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return state_file_op(ctx, __func__, "saving session", false, [&] {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    });
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    return state_file_op(ctx, __func__, "saving sequence state", (size_t) 0, [&] {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    });
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return state_file_op(ctx, __func__, "loading sequence state", (size_t) 0, [&] {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    });
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();
    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();
    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

// processing

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

// 1 (no memory slot) is for the caller to handle
int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

// perf

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    return ctx ? ctx->perf_get_data() : llama_perf_context_data{};
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

// training

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(dataset, result_train, result_eval, idata_split, callback_train, callback_eval);
}
