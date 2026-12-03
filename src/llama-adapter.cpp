#include "llama-adapter.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <map>
#include <stdexcept>

namespace {

// One no_alloc context per buffer type, each with room for n_tensors tensors. The contexts are owned by `owner`.
struct buft_contexts {
    size_t n_tensors;
    std::vector<ggml_context_ptr> & owner;
    std::map<ggml_backend_buffer_type_t, ggml_context *> by_buft;

    ggml_context * get(ggml_backend_buffer_type_t buft) {
        const auto it = by_buft.find(buft);
        if (it != by_buft.end()) {
            return it->second;
        }
        ggml_context * ctx = ggml_init({ n_tensors * ggml_tensor_overhead(), nullptr, true });
        if (ctx) {
            by_buft[buft] = ctx;
            owner.emplace_back(ctx);
        }
        return ctx;
    }
};

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

int32_t copy_text(const std::string * text, char * buf, size_t buf_size) {
    if (!text) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", text->c_str());
}

// the i-th metadata entry in iteration order, nullptr when out of range
const std::pair<const std::string, std::string> * meta_at(const llama_adapter_lora * adapter, int32_t i) {
    if (i < 0 || i >= (int32_t) adapter->gguf_kv.size()) {
        return nullptr;
    }
    return &*std::next(adapter->gguf_kv.begin(), i);
}

} // namespace

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    const bool applied = il >= 0 && il >= layer_start && il <= layer_end && (size_t) il < tensors.size();
    return applied ? tensors[il] : nullptr;
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int il) const {
    ggml_tensor * dir = tensor_for(il);
    return dir ? ggml_add(ctx, cur, dir) : cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;
    const size_t n_layer = hparams.n_layer();

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    buft_contexts dev_ctxs { n_layer, ctxs, {} };

    tensors.reserve(n_layer);
    tensors.push_back(nullptr);
    for (size_t il = 1; il < n_layer; il++) {
        ggml_context * ctx = dev_ctxs.get(model.select_buft(il));
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd));
    }

    bufs.reserve(dev_ctxs.by_buft.size());
    for (const auto & [buft, ctx] : dev_ctxs.by_buft) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // the tensors stay allocated for a later vector
        layer_start = layer_end = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty() && !init(model)) {
        return false;
    }

    layer_start = il_start;
    layer_end   = il_end;

    // layers the data does not reach keep their values
    for (size_t il = 1; il < hparams.n_layer() && il * n_embd <= len; il++) {
        ggml_backend_tensor_set(tensors[il], data + (il - 1) * n_embd, 0, n_embd * sizeof(float));
    }

    return true;
}

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const auto it = ab_map.find(w->name);
    return it == ab_map.end() ? nullptr : &it->second;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_meta = nullptr;
    gguf_context_ptr gguf_owner { gguf_init_from_file_ptr(file, { /*no_alloc*/ true, &ctx_meta }) };
    if (!gguf_owner) {
        throw std::runtime_error("failed to load lora adapter from file");
    }
    const gguf_context * gguf = gguf_owner.get();
    ggml_context_ptr ctx { ctx_meta };

    // constructed after the GGUF is parsed: it moves the file position
    llama_file data_file(file);

    LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

    const size_t max_print_len = 40;
    for (int i = 0; i < gguf_get_n_kv(gguf); i++) {
        const gguf_type type = gguf_get_kv_type(gguf, i);
        const char *    key  = gguf_get_key(gguf, i);

        std::string value     = gguf_kv_to_str(gguf, i, max_print_len);
        std::string type_name = gguf_type_name(type);
        if (type == GGUF_TYPE_ARRAY) {
            type_name += format("[%s,%zu]", gguf_type_name(gguf_get_arr_type(gguf, i)), gguf_get_arr_n(gguf, i));
        } else {
            adapter.gguf_kv.emplace(key, value);
        }

        if (value.size() > max_print_len) {
            value = format("%.*s...", (int) max_print_len - 3, value.c_str());
        }
        replace_all(value, "\n", "\\n");

        LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, key, type_name.c_str(), value.c_str());
    }

    const LLM_KV kv(LLM_ARCH_UNKNOWN);
    // empty when the file has no such key
    const auto meta_str = [&](llm_kv key) -> std::string {
        const int id = gguf_find_key(gguf, kv(key).c_str());
        return id < 0 ? "" : gguf_get_val_str(gguf, id);
    };

    const std::string general_type = meta_str(LLM_KV_GENERAL_TYPE);
    if (general_type != "adapter") {
        throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
    }
    if (llm_arch_from_string(meta_str(LLM_KV_GENERAL_ARCHITECTURE)) != model.arch) {
        throw std::runtime_error("model arch and LoRA arch mismatch");
    }
    const std::string adapter_type = meta_str(LLM_KV_ADAPTER_TYPE);
    if (adapter_type != "lora") {
        throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
    }

    const int alpha_id = gguf_find_key(gguf, kv(LLM_KV_ADAPTER_LORA_ALPHA).c_str());
    adapter.alpha = alpha_id < 0 ? 0.0f : gguf_get_val_f32(gguf, alpha_id);

    const std::string alora_key = kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
    const int alora_id = gguf_find_key(gguf, alora_key.c_str());
    if (alora_id >= 0) {
        if (gguf_get_kv_type(gguf, alora_id) != GGUF_TYPE_ARRAY) {
            throw std::runtime_error("invalid gguf type for " + alora_key);
        }
        if (gguf_get_arr_type(gguf, alora_id) != GGUF_TYPE_UINT32) {
            throw std::runtime_error("invalid gguf element type for " + alora_key);
        }
        const auto * tokens = (const llama_token *) gguf_get_arr_data(gguf, alora_id);
        adapter.alora_invocation_tokens.assign(tokens, tokens + gguf_get_arr_n(gguf, alora_id));
    }

    // tensors of the file by the name of the model tensor they adapt; sorted, so that errors come in name order
    std::map<std::string, llama_adapter_lora_weight> file_ab;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
        std::string name(t->name);
        const bool is_a = ends_with(name, ".lora_a");
        if (is_a || ends_with(name, ".lora_b")) {
            replace_all(name, is_a ? ".lora_a" : ".lora_b", "");
            auto & w = file_ab[name];
            (is_a ? w.a : w.b) = t;
        } else if (!ends_with(name, "_norm.weight")) { // norm vectors are not applied
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // buffer types the CPU back end repacks weights into; they cannot hold adapter tensors
    std::vector<ggml_backend_buffer_type_t> repack_bufts;
    const auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    if (get_extra_bufts) {
        for (auto * buft = get_extra_bufts(cpu_dev); buft && *buft; buft++) {
            repack_bufts.push_back(*buft);
        }
    }

    buft_contexts dev_ctxs { (size_t) gguf_get_n_tensors(gguf), adapter.ctxs, {} };

    for (const auto & [name, w] : file_ab) {
        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        const auto * base = model.get_tensor(name.c_str());
        if (!base) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // a folded matmul weight is fine, its delta gets the primal input; a latent lookup table stores rotated rows
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(base->buffer);
        if (std::find(repack_bufts.begin(), repack_bufts.end(), buft) != repack_bufts.end()) {
            LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, base->name, ggml_backend_buft_name(buft));
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, base->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = dev_ctxs.get(buft);

        // for token_embd, B is not transposed and A and B change places
        const bool is_token_embd = ends_with(name, "token_embd.weight");
        const bool shape_ok = is_token_embd
            ? base->ne[0] == w.b->ne[1] && base->ne[1] == w.a->ne[1]
            : base->ne[0] == w.a->ne[0] && base->ne[1] == w.b->ne[1];
        if (!shape_ok) {
            throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
        }
        if (!is_token_embd && w.a->ne[1] != w.b->ne[0]) {
            throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
        }

        llama_adapter_lora_weight dev(ggml_dup_tensor(dev_ctx, w.a), ggml_dup_tensor(dev_ctx, w.b));
        ggml_set_name(dev.a, w.a->name);
        ggml_set_name(dev.b, w.b->name);
        adapter.ab_map[name] = dev;
    }

    adapter.bufs.reserve(dev_ctxs.by_buft.size());
    for (const auto & [buft, dev_ctx] : dev_ctxs.by_buft) {
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(dev_ctx, buft) };
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for lora adapter\n");
        }
        LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
        adapter.bufs.push_back(std::move(buf));
    }

    std::vector<uint8_t> staging;
    const auto load = [&](const ggml_tensor * src, ggml_tensor * dst) {
        const size_t offs = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, gguf_find_tensor(gguf, src->name));
        const size_t size = ggml_nbytes(src);
        if (offs + size < offs || offs + size > data_file.size()) {
            throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", src->name));
        }
        staging.resize(size);
        data_file.seek(offs, SEEK_SET);
        data_file.read_raw(staging.data(), size);
        ggml_backend_tensor_set(dst, staging.data(), 0, size);
    };
    for (const auto & [name, dev] : adapter.ab_map) {
        const auto & src = file_ab[name];
        load(src.a, dev.a);
        load(src.b, dev.b);
    }

    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    auto adapter = std::make_unique<llama_adapter_lora>(model);
    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());
        return nullptr;
    }

    return adapter.release();
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto it = adapter->gguf_kv.find(key);
    return copy_text(it == adapter->gguf_kv.end() ? nullptr : &it->second, buf, buf_size);
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int32_t) adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    const auto * entry = meta_at(adapter, i);
    return copy_text(entry ? &entry->first : nullptr, buf, buf_size);
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    const auto * entry = meta_at(adapter, i);
    return copy_text(entry ? &entry->second : nullptr, buf, buf_size);
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter && adapter->model) {
        adapter->model->loras.erase(adapter);
    }
    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const llama_adapter_lora * adapter) {
    return adapter ? adapter->alora_invocation_tokens.size() : 0;
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}

// The adapters and the control vector of a context are members of llama_context, whose source file is written
// apart from this one. Where that file defines these two functions, its definitions replace the weak ones here;
// these forward to the member functions of the context when it has them.
#if defined(__GNUC__)
#    define LLAMA_ADAPTER_WEAK __attribute__((weak))
#else
#    define LLAMA_ADAPTER_WEAK
#endif

namespace {

// the int overloads are preferred and drop out when the context has no such member
template <typename C>
auto ctx_set_loras(C * ctx, llama_adapter_lora ** adapters, size_t n_adapters, float * scales, int)
        -> decltype(ctx->set_adapters_lora(adapters, n_adapters, scales), int32_t()) {
    ctx->set_adapters_lora(adapters, n_adapters, scales);
    return 0;
}

template <typename C>
int32_t ctx_set_loras(C *, llama_adapter_lora **, size_t, float *, long) {
    LLAMA_LOG_ERROR("%s: the context cannot take LoRA adapters\n", "llama_set_adapters_lora");
    return -1;
}

template <typename C>
auto ctx_set_cvec(C * ctx, const float * data, size_t len, int32_t n_embd, int32_t il_start, int32_t il_end, int)
        -> decltype(ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end), int32_t()) {
    return ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end) ? 0 : -1;
}

template <typename C>
int32_t ctx_set_cvec(C *, const float *, size_t, int32_t, int32_t, int32_t, long) {
    LLAMA_LOG_ERROR("%s: the context cannot take a control vector\n", "llama_set_adapter_cvec");
    return -1;
}

} // namespace

LLAMA_ADAPTER_WEAK int32_t llama_set_adapters_lora(
        llama_context * ctx,
        llama_adapter_lora ** adapters,
        size_t n_adapters,
        float * scales) {
    return ctx_set_loras(ctx, adapters, n_adapters, scales, 0);
}

LLAMA_ADAPTER_WEAK int32_t llama_set_adapter_cvec(
        llama_context * ctx,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    return ctx_set_cvec(ctx, data, len, n_embd, il_start, il_end, 0);
}
