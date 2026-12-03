#pragma once

#include "gguf.h"
#include "llama.h"
#include "llama-arch.h"

#include <string>

// Collects the metadata and the tensors of a loaded model in a GGUF context and writes it to a file.
struct llama_model_saver {
    struct gguf_context * gguf_ctx = nullptr;
    const struct llama_model * model;
    const struct LLM_KV llm_kv;

    // aborts for an architecture that llama_arch_supports_save() excludes
    llama_model_saver(const struct llama_model * model);
    ~llama_model_saver();

    // a tensor whose name is already added is skipped; only the RoPE frequency tensors may repeat
    void add_tensor(const struct ggml_tensor * tensor);

    void add_kv_from_model();

    void add_tensors_from_model();

    // the tensor data is read from the model while writing
    void save(const std::string & path_model);
};
