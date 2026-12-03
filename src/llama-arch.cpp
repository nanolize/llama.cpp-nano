#include "llama-arch.h"

#include "llama-ext.h"
#include "llama-impl.h"

#include <algorithm>
#include <array>
#include <stdexcept>

// indexed by enumerator
#define X(id, name) name,
static const std::array ARCH_NAMES = { LLM_ARCH_LIST(X) };
static const std::array KV_NAMES   = { LLM_KV_LIST(X) };
#undef X

#define X(id, name, op) name,
static const std::array TENSOR_NAMES = { LLM_TENSOR_LIST(X, X, X) };
#undef X

#define INFO_I(id, name, op) llm_tensor_info{ LLM_TENSOR_LAYER_INPUT,     GGML_OP_##op },
#define INFO_R(id, name, op) llm_tensor_info{ LLM_TENSOR_LAYER_REPEATING, GGML_OP_##op },
#define INFO_O(id, name, op) llm_tensor_info{ LLM_TENSOR_LAYER_OUTPUT,    GGML_OP_##op },
static const std::array TENSOR_INFOS = { LLM_TENSOR_LIST(INFO_I, INFO_R, INFO_O) };

static std::string with_suffix(std::string name, const char * suffix) {
    if (suffix) {
        name.append(".").append(suffix);
    }
    return name;
}

LLM_KV::LLM_KV(llm_arch arch, const char * suffix) : arch(arch), suffix(suffix) {}

std::string LLM_KV::operator()(llm_kv kv) const {
    return with_suffix(::format(KV_NAMES.at(kv), ARCH_NAMES.at(arch)), suffix);
}

LLM_TN_IMPL::LLM_TN_IMPL(llm_arch arch, llm_tensor tensor, const char * suffix, int bid, int xid)
    : arch(arch), tensor(tensor), suffix(suffix), bid(bid), xid(xid) {}

std::string LLM_TN_IMPL::str() const {
    if ((size_t) tensor >= TENSOR_NAMES.size()) {
        GGML_ABORT("unknown tensor name for tensor id %d", static_cast<int>(tensor));
    }
    return with_suffix(::format(TENSOR_NAMES[tensor], bid, xid), suffix);
}

std::vector<llm_arch> llm_arch_all() {
    std::vector<llm_arch> archs(ARCH_NAMES.size());
    for (size_t i = 0; i < archs.size(); ++i) {
        archs[i] = (llm_arch) i;
    }
    return archs;
}

const char * llm_arch_name(llm_arch arch) {
    return (size_t) arch < ARCH_NAMES.size() ? ARCH_NAMES[arch] : "unknown";
}

llm_arch llm_arch_from_string(const std::string & name) {
    const auto it = std::find(ARCH_NAMES.begin(), ARCH_NAMES.end(), name);
    return it == ARCH_NAMES.end() ? LLM_ARCH_UNKNOWN : (llm_arch) (it - ARCH_NAMES.begin());
}

const llm_tensor_info & llm_tensor_info_for(llm_tensor tensor) {
    const llm_tensor_info & info = TENSOR_INFOS.at(tensor);
    if (info.op == GGML_OP_COUNT) {
        throw std::out_of_range("no tensor info");
    }
    return info;
}

static bool one_of(llm_arch arch, std::initializer_list<llm_arch> archs) {
    return std::find(archs.begin(), archs.end(), arch) != archs.end();
}

bool llm_arch_is_recurrent(const llm_arch & arch) {
    return one_of(arch, {
        LLM_ARCH_MAMBA, LLM_ARCH_MAMBA2, LLM_ARCH_RWKV6, LLM_ARCH_RWKV6QWEN2, LLM_ARCH_RWKV7, LLM_ARCH_ARWKV7,
    });
}

bool llm_arch_is_hybrid(const llm_arch & arch) {
    return one_of(arch, {
        LLM_ARCH_JAMBA, LLM_ARCH_FALCON_H1, LLM_ARCH_PLAMO2, LLM_ARCH_GRANITE_HYBRID, LLM_ARCH_LFM2, LLM_ARCH_LFM2MOE,
        LLM_ARCH_LFM3, LLM_ARCH_ZAYA1, LLM_ARCH_NEMOTRON_H, LLM_ARCH_NEMOTRON_H_MOE, LLM_ARCH_METIS16,
        LLM_ARCH_QWEN3NEXT, LLM_ARCH_KIMI_LINEAR, LLM_ARCH_BAILINGMOE3, LLM_ARCH_KIMI_K3, LLM_ARCH_KIMI_K31,
        LLM_ARCH_RAON1_MINI, LLM_ARCH_GLM5_NEXT, LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE, LLM_ARCH_CLOVER_MOE,
        LLM_ARCH_QWEN4EXP, LLM_ARCH_DEEPSEEK4, LLM_ARCH_DEEPSEEK41, LLM_ARCH_MINIMAX_01, LLM_ARCH_ZONOS3,
        LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP,
    });
}

bool llm_arch_is_diffusion(const llm_arch & arch) {
    return one_of(arch, { LLM_ARCH_DREAM, LLM_ARCH_LLADA, LLM_ARCH_LLADA_MOE, LLM_ARCH_RND1 });
}

bool llm_arch_supports_rs_rollback(const llm_arch & arch) {
    return one_of(arch, {
        LLM_ARCH_KIMI_K3, LLM_ARCH_KIMI_K31, LLM_ARCH_RAON1_MINI, LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE,
        LLM_ARCH_CLOVER_MOE, LLM_ARCH_QWEN4EXP, LLM_ARCH_DEEPSEEK4, LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM5_NEXT,
        LLM_ARCH_NEMOTRON_H, LLM_ARCH_NEMOTRON_H_MOE, LLM_ARCH_LFM2, LLM_ARCH_LFM2MOE, LLM_ARCH_LFM3,
        LLM_ARCH_BAILINGMOE3, LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP,
    });
}

bool llm_arch_supports_mixed_batch(const llm_arch & arch) {
    return !one_of(arch, {
        LLM_ARCH_COGVLM, LLM_ARCH_DEEPSEEK4, LLM_ARCH_DEEPSEEK41, LLM_ARCH_GRANITE_SWITCH, LLM_ARCH_EAGLE3,
        LLM_ARCH_DFLASH, LLM_ARCH_GEMMA4_ASSISTANT, LLM_ARCH_LIMITE, LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP,
    });
}

bool llm_arch_supports_sm_tensor(const llm_arch & arch) {
    return !one_of(arch, {
        LLM_ARCH_CLOVER_MOE, LLM_ARCH_ZAYA1, LLM_ARCH_GROK, LLM_ARCH_MPT, LLM_ARCH_BLOOM, LLM_ARCH_JAIS,
        LLM_ARCH_REFACT, LLM_ARCH_PLAMO2, LLM_ARCH_MINICPM3, LLM_ARCH_GEMMA3N, LLM_ARCH_MAMBA, LLM_ARCH_MAMBA2,
        LLM_ARCH_JAMBA, LLM_ARCH_FALCON_H1, LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP, LLM_ARCH_OLMO2,
        LLM_ARCH_OLMOE, LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_HY_V4, LLM_ARCH_HY_V4_FLASH,
        LLM_ARCH_DOTS3NOTE, LLM_ARCH_XING4_0, LLM_ARCH_GLM_DSA, LLM_ARCH_BITNET, LLM_ARCH_T5, LLM_ARCH_NEMOTRON_H,
        LLM_ARCH_NEMOTRON_H_MOE, LLM_ARCH_GRANITE_HYBRID, LLM_ARCH_MINIMAX_01, LLM_ARCH_MINIMAX_M2,
        LLM_ARCH_MINIMAX_M3, LLM_ARCH_MISTRAL4, LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_MELLUM, LLM_ARCH_FLINT,
        LLM_ARCH_LAGUNA, LLM_ARCH_KIMI_LINEAR, LLM_ARCH_BAILINGMOE3, LLM_ARCH_KIMI_K3, LLM_ARCH_KIMI_K31,
        LLM_ARCH_RAON1_MINI, LLM_ARCH_QWEN3TTS, LLM_ARCH_LIMITE,
    });
}

bool llm_arch_mmid_down_bf16(const llm_arch & arch) {
    return one_of(arch, { LLM_ARCH_MISTRAL4, LLM_ARCH_MELLUM, LLM_ARCH_FLINT, LLM_ARCH_LAGUNA });
}

bool llama_arch_supports_save(llm_arch arch) {
    return !one_of(arch, {
        LLM_ARCH_SENSENOVA_U1, LLM_ARCH_GEMMA3N, LLM_ARCH_BITNET, LLM_ARCH_T5, LLM_ARCH_APERTUS, LLM_ARCH_STEP35,
        LLM_ARCH_CLEF, LLM_ARCH_INKLING2_LOOP, LLM_ARCH_VLLM_DECISION2,
    });
}

std::vector<llm_arch> llama_arch_all() {
    return llm_arch_all();
}

const char * llama_arch_name(llm_arch arch) {
    return llm_arch_name(arch);
}

llm_arch llama_arch_from_string(const std::string & name) {
    return llm_arch_from_string(name);
}

std::string llama_arch_kv_name(llm_arch arch, llm_kv key) {
    return LLM_KV(arch)(key);
}

bool llama_arch_supports_sm_tensor(llm_arch arch) {
    return llm_arch_supports_sm_tensor(arch);
}

bool llama_arch_supports_mixed_batch(llm_arch arch) {
    return llm_arch_supports_mixed_batch(arch);
}
