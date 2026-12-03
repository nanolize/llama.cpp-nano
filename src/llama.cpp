#include "llama.h"

#include "llama-impl.h"
#include "llama-version.h"

#include "llama-chat.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:     return "auto";
        case LLAMA_FLASH_ATTN_TYPE_DISABLED: return "disabled";
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:  return "enabled";
    }
    GGML_ABORT("fatal error");
}

static const struct {
    llama_load_mode mode;
    const char *    name;
} load_modes[] = {
    { LLAMA_LOAD_MODE_AUTO,       "auto"       },
    { LLAMA_LOAD_MODE_NONE,       "none"       },
    { LLAMA_LOAD_MODE_MMAP,       "mmap"       },
    { LLAMA_LOAD_MODE_MLOCK,      "mlock"      },
    { LLAMA_LOAD_MODE_MMAP_MLOCK, "mmap+mlock" },
    { LLAMA_LOAD_MODE_DIRECT_IO,  "dio"        },
};

const char * llama_load_mode_name(enum llama_load_mode load_mode) {
    for (const auto & m : load_modes) {
        if (m.mode == load_mode) {
            return m.name;
        }
    }
    GGML_ABORT("fatal error");
}

enum llama_load_mode llama_load_mode_from_str(const char * str) {
    for (const auto & m : load_modes) {
        if (std::strcmp(str, m.name) == 0) {
            return m.mode;
        }
    }
    GGML_ABORT("unknown load mode: %s", str);
}

size_t llama_max_devices(void) {
    return 16;
}

size_t llama_max_tensor_buft_overrides() {
    return 4096;
}

bool llama_supports_mmap(void) {
    return llama_mmap::SUPPORTED;
}

bool llama_supports_mlock(void) {
    return llama_mlock::SUPPORTED;
}

static void load_backends_if_none() {
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }
}

bool llama_supports_gpu_offload(void) {
    load_backends_if_none();
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
        || ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU)
        || llama_supports_rpc();
}

bool llama_supports_rpc(void) {
    load_backends_if_none();
    return ggml_backend_reg_by_name("RPC") != nullptr;
}

const char * llama_version(void) {
    return LLAMA_VERSION;
}

void llama_backend_init(void) {
    ggml_time_init();

    // creating a context fills the f16 conversion tables
    ggml_free(ggml_init({ 0, NULL, false }));

    load_backends_if_none();
}

void llama_numa_init(enum ggml_numa_strategy numa) {
    if (numa == GGML_NUMA_STRATEGY_DISABLED) {
        return;
    }
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu && "CPU backend is not loaded");
    using numa_init_t = decltype(ggml_numa_init) *;
    if (auto * init = (numa_init_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_cpu_numa_init")) {
        init(numa);
    }
}

void llama_backend_free(void) {
    ggml_quantize_free();
}

int64_t llama_time_us(void) {
    return ggml_time_us();
}

static llama_device meta_device(llama_model * model, ggml_backend_dev_t * devs, size_t n_devs) {
    model->get_split_state_ud = { n_devs, model };
    return { true, ggml_backend_meta_device(devs, n_devs, llama_meta_device_get_split_state, &model->get_split_state_ud) };
}

// fills model->devices; false when the parameters name no usable device
static bool llama_prepare_model_devices(const llama_model_params & params, llama_model * model) {
    const bool tensor_parallel = params.split_mode == LLAMA_SPLIT_MODE_TENSOR;
    auto & devices = model->devices;
    const auto name = ggml_backend_dev_name;
    const auto desc = ggml_backend_dev_description;

    if (params.devices) {
        size_t n_devs = 0;
        while (params.devices[n_devs]) {
            n_devs++;
        }
        if (!tensor_parallel) {
            for (size_t i = 0; i < n_devs; ++i) {
                devices.push_back({ false, params.devices[i] });
            }
        } else if (n_devs == 0) {
            LLAMA_LOG_ERROR("%s: LLAMA_SPLIT_MODE_TENSOR needs >= 1 devices\n", __func__);
            return false;
        } else {
            LLAMA_LOG_INFO("%s: creating a Meta device with %zu devices\n", __func__, n_devs);
            for (size_t i = 0; i < n_devs; ++i) {
                LLAMA_LOG_INFO("%s: - device %zu: %s\n", __func__, i, name(params.devices[i]));
            }
            devices.push_back(meta_device(model, params.devices, n_devs));
        }
    } else if (tensor_parallel) {
        std::vector<ggml_backend_dev_t> devs;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                devs.push_back(dev);
            } else {
                LLAMA_LOG_INFO("%s: skipping %s (%s) for tensor parallelism\n", __func__, name(dev), desc(dev));
            }
        }
        if (devs.empty()) {
            LLAMA_LOG_ERROR("%s: LLAMA_SPLIT_MODE_TENSOR needs >= 1 devices\n", __func__);
            return false;
        }

        LLAMA_LOG_INFO("%s: creating a Meta device for tensor parallelism from %zu devices:\n", __func__, devs.size());
        for (size_t i = 0; i < devs.size(); ++i) {
            LLAMA_LOG_INFO("%s: - device %zu: %s (%s)\n", __func__, i, name(devs[i]), desc(devs[i]));
        }
        devices.push_back(meta_device(model, devs.data(), devs.size()));
    } else {
        // CPU and accelerator devices are not listed: the model falls back to them by itself
        std::vector<llama_device> gpus, igpus, rpc_servers;

        const auto device_id = [](ggml_backend_dev_t dev) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            return props.device_id;
        };

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

            switch (ggml_backend_dev_type(dev)) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:
                case GGML_BACKEND_DEVICE_TYPE_ACCEL:
                    break;

                case GGML_BACKEND_DEVICE_TYPE_GPU: {
                    if (std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
                        rpc_servers.push_back({ false, dev });
                        break;
                    }
                    // one physical GPU may be listed by several backends
                    const char * id = device_id(dev);
                    const auto same = std::find_if(gpus.begin(), gpus.end(), [&](const llama_device & d) {
                        const char * other = device_id(d.dev);
                        return id && other && std::strcmp(id, other) == 0;
                    });
                    if (same == gpus.end()) {
                        gpus.push_back({ false, dev });
                    } else {
                        LLAMA_LOG_INFO("%s: skipping device %s (%s) with id %s - already using device %s (%s) with the same id\n",
                                __func__, name(dev), desc(dev), id ? id : "unknown id", name(same->dev), desc(same->dev));
                    }
                    break;
                }

                case GGML_BACKEND_DEVICE_TYPE_IGPU:
                    // an integrated GPU is seen by several backends: keep those of the first backend only
                    if (igpus.empty() || reg == ggml_backend_dev_backend_reg(igpus.back().dev)) {
                        igpus.push_back({ false, dev });
                    }
                    break;

                case GGML_BACKEND_DEVICE_TYPE_META:
                    GGML_ABORT("fatal error");
            }
        }

        // RPC servers first, to keep the network transfers small; integrated GPUs only without a discrete one
        devices.insert(devices.begin(), rpc_servers.begin(), rpc_servers.end());
        const auto & local = gpus.empty() ? igpus : gpus;
        devices.insert(devices.end(), local.begin(), local.end());
    }

    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && !devices.empty()) {
        if (params.main_gpu >= (int) devices.size()) {
            LLAMA_LOG_ERROR("%s: invalid value for main_gpu: %d (available devices: %zu)\n", __func__, params.main_gpu, devices.size());
            return false;
        }
        std::vector<llama_device> main;
        if (params.main_gpu >= 0) {
            main.push_back(devices[params.main_gpu]);
        }
        devices.swap(main);
    }

    for (const auto & dev : devices) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev.dev, &props);
        LLAMA_LOG_INFO("%s: using device %s (%s) (%s) - %zu MiB free\n", __func__,
                name(dev.dev), desc(dev.dev), props.device_id ? props.device_id : "unknown id", props.memory_free/1024/1024);
    }

    return true;
}

template <typename F>
static void rethrow_as(const char * what, F && step) {
    try {
        step();
    } catch (const std::exception & e) {
        throw std::runtime_error(what + std::string(e.what()));
    }
}

// 0 and the model on success, -1 on an error, -2 when the progress callback cancelled the load
static int llama_model_load(struct gguf_context * metadata, llama_model_set_tensor_data_t set_tensor_data, void * set_tensor_data_ud,
        const std::string & fname, std::vector<std::string> & splits, FILE * file, llama_model_params & params, llama_model *& result) {
    try {
        llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file, params.load_mode,
                params.check_tensors, params.no_alloc, params.load_mtp, params.kv_overrides, params.tensor_buft_overrides);
        ml.lazy.mode = params.lazy_mode;
        ml.print_info();

        std::unique_ptr<llama_model> model(llama_model_create(ml, params));
        if (!llama_prepare_model_devices(params, model.get())) {
            return -1;
        }

        // the first eval measures the load time again, to count the page faults that mmap() defers
        model->t_load_us = 0;
        time_meas tm(model->t_load_us);
        model->t_start_us = tm.t_start_us;

        model->hparams.vocab_only = params.vocab_only;

        rethrow_as("error loading model hyperparameters: ", [&] { model->load_hparams(ml); });
        if (model->arch == LLM_ARCH_CLIP) {
            throw std::runtime_error("CLIP cannot be used as main model, use it with --mmproj instead");
        }
        rethrow_as("error loading model vocabulary: ", [&] { model->load_vocab(ml); });

        model->load_stats(ml);
        model->print_info();

        if (params.vocab_only) {
            LLAMA_LOG_INFO("%s: vocab only - skipping tensors\n", __func__);
        } else if (!model->load_tensors(ml)) {
            return -2;
        }

        result = model.release();
        return 0;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return -1;
    }
}

static struct llama_model * llama_model_load_from_file_impl(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & path_model,
        std::vector<std::string> & splits,
        FILE * file,
        struct llama_model_params params) {
    if ((metadata != nullptr) + !path_model.empty() + (file != nullptr) != 1) {
        LLAMA_LOG_ERROR("%s: exactly one out metadata, path_model, and file must be defined\n", __func__);
        return nullptr;
    }

    ggml_time_init();

    if (!params.vocab_only && ggml_backend_reg_count() == 0) {
        LLAMA_LOG_ERROR("%s: no backends are loaded. hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    // without a callback of the caller, one dot is logged for each percent
    unsigned percent_logged = 0;
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &percent_logged;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned & logged = *(unsigned *) ctx;
            const unsigned percent = (unsigned) (100 * progress);
            while (logged < percent) {
                logged = percent;
                LLAMA_LOG_CONT(".");
                if (percent >= 100) {
                    LLAMA_LOG_CONT("\n");
                }
            }
            return true;
        };
    }

    llama_model * model = nullptr;
    const int status = llama_model_load(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, file, params, model);
    if (status == -1) {
        LLAMA_LOG_ERROR("%s: failed to load model\n", __func__);
    } else if (status == -2) {
        LLAMA_LOG_INFO("%s: cancelled model load\n", __func__);
    }
    return model;
}

struct llama_model * llama_model_init_from_user(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        struct llama_model_params params) {
    GGML_ASSERT(metadata != nullptr);
    std::vector<std::string> splits;
    params.load_mode       = LLAMA_LOAD_MODE_NONE;
    params.use_extra_bufts = false;
    return llama_model_load_from_file_impl(metadata, set_tensor_data, set_tensor_data_ud, "", splits, nullptr, params);
}

struct llama_model * llama_model_load_from_file(const char * path_model, struct llama_model_params params) {
    std::vector<std::string> splits;
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, nullptr, params);
}

struct llama_model * llama_model_load_from_splits(const char ** paths, size_t n_paths, struct llama_model_params params) {
    if (n_paths == 0) {
        LLAMA_LOG_ERROR("%s: list of splits is empty\n", __func__);
        return nullptr;
    }
    std::vector<std::string> splits(paths, paths + n_paths);
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, splits.front(), splits, nullptr, params);
}

struct llama_model * llama_model_load_from_file_ptr(FILE * file, struct llama_model_params params) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }
    std::vector<std::string> splits;
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, "", splits, file, params);
}

int32_t llama_chat_apply_template(
        const char * tmpl,
        const struct llama_chat_message * chat,
        size_t n_msg,
        bool add_ass,
        char * buf,
        int32_t length) {
    const llm_chat_template detected = llm_chat_detect_template(tmpl ? tmpl : "chatml");
    if (detected == LLM_CHAT_TEMPLATE_UNKNOWN) {
        return -1;
    }

    std::vector<const llama_chat_message *> messages(n_msg);
    for (size_t i = 0; i < n_msg; i++) {
        messages[i] = chat + i;
    }

    std::string text;
    const int32_t res = llm_chat_apply_template(detected, messages, text, add_ass);
    if (res >= 0 && buf && length > 0) {
        strncpy(buf, text.c_str(), length);
    }
    return res;
}

#define SPLIT_SUFFIX_FORMAT "-%05d-of-%05d.gguf"

int32_t llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int32_t split_no, int32_t split_count) {
    const int n = snprintf(split_path, maxlen, "%s" SPLIT_SUFFIX_FORMAT, path_prefix, split_no + 1, split_count);
    return n < 0 || (size_t) n >= maxlen ? 0 : n;
}

int32_t llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int32_t split_no, int32_t split_count) {
    char suffix[32];
    snprintf(suffix, sizeof(suffix), SPLIT_SUFFIX_FORMAT, split_no + 1, split_count);
    const size_t n_suffix = strlen(suffix);
    const size_t n_path   = strlen(split_path);

    if (n_path <= n_suffix || strcmp(split_path + n_path - n_suffix, suffix) != 0) {
        return 0;
    }

    const size_t n_prefix = n_path - n_suffix;
    snprintf(split_prefix, std::min(n_prefix + 1, maxlen), "%s", split_path);
    return (int32_t) n_prefix;
}

const char * llama_print_system_info(void) {
    static std::string s;
    s.clear();

    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto * reg = ggml_backend_reg_get(i);
        auto * get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
        if (!get_features) {
            continue;
        }
        s += ggml_backend_reg_name(reg);
        s += " : ";
        for (auto * feature = get_features(reg); feature->name; feature++) {
            s += feature->name;
            s += " = ";
            s += feature->value;
            s += " | ";
        }
    }

    return s.c_str();
}
