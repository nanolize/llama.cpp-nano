#include "llama-impl.h"
#include "llama-mmap.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cinttypes>
#include <climits>
#include <cstdarg>
#include <cstring>

static struct {
    ggml_log_callback callback  = llama_log_callback_default;
    void *            user_data = nullptr;
} g_log;

// returns what vsnprintf returns; res is left alone when that is negative
static int vformat(std::string & res, const char * fmt, va_list args) {
    va_list args_long;
    va_copy(args_long, args);
    char buf[128];
    const int len = vsnprintf(buf, sizeof(buf), fmt, args);
    if (len >= (int) sizeof(buf)) {
        res.resize(len);
        vsnprintf(&res[0], (size_t) len + 1, fmt, args_long);
    } else if (len >= 0) {
        res.assign(buf, len);
    }
    va_end(args_long);
    return len;
}

void llama_log_get(ggml_log_callback * log_callback, void ** user_data) {
    ggml_log_get(log_callback, user_data);
}

void llama_log_set(ggml_log_callback log_callback, void * user_data) {
    ggml_log_set(log_callback, user_data);
    g_log.callback  = log_callback ? log_callback : llama_log_callback_default;
    g_log.user_data = user_data;
}

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    std::string text;
    va_list args;
    va_start(args, format);
    vformat(text, format, args);
    va_end(args);
    g_log.callback(level, text.c_str(), g_log.user_data);
}

void llama_log_callback_default(ggml_log_level, const char * text, void *) {
    fputs(text, stderr);
    fflush(stderr);
}

std::string format(const char * fmt, ...) {
    std::string res;
    va_list args;
    va_start(args, fmt);
    const int len = vformat(res, fmt, args);
    va_end(args);
    GGML_ASSERT(len >= 0 && len < INT_MAX); // NOLINT
    return res;
}

void replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string res;
    res.reserve(s.size());
    size_t from = 0;
    for (size_t at; (at = s.find(search, from)) != std::string::npos; from = at + search.size()) {
        res.append(s, from, at - from).append(replace);
    }
    res.append(s, from, std::string::npos);
    s.swap(res);
}

time_meas::time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

time_meas::~time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows) {
    if (n_rows == 0 || !tensor || !tensor->data || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
        return;
    }
    GGML_ASSERT(ggml_is_matrix(tensor));

    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);

    llama_memory_ranges ranges(n_rows);
    for (size_t i = 0; i < n_rows; i++) {
        GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1]);
        ranges[i] = { (const char *) tensor->data + (size_t) rows[i] * tensor->nb[1], row_size };
    }
    llama_prefetch(std::move(ranges));
}

static std::string shape_to_str(const int64_t * ne, size_t n_dims) {
    std::string res;
    for (size_t i = 0; i < n_dims; i++) {
        res += format(i == 0 ? "%6" PRId64 : ", %6" PRId64, ne[i]);
    }
    return res;
}

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne) {
    return shape_to_str(&ne.at(0), ne.size());
}

std::string llama_format_tensor_shape(const struct ggml_tensor * t) {
    return shape_to_str(t->ne, GGML_MAX_DIMS);
}

template <typename T>
static std::string number_at(const void * data, size_t i) {
    return std::to_string(((const T *) data)[i]);
}

static std::string gguf_value_to_str(enum gguf_type type, const void * data, size_t i) {
    switch (type) {
        case GGUF_TYPE_UINT8:   return number_at<uint8_t >(data, i);
        case GGUF_TYPE_INT8:    return number_at<int8_t  >(data, i);
        case GGUF_TYPE_UINT16:  return number_at<uint16_t>(data, i);
        case GGUF_TYPE_INT16:   return number_at<int16_t >(data, i);
        case GGUF_TYPE_UINT32:  return number_at<uint32_t>(data, i);
        case GGUF_TYPE_INT32:   return number_at<int32_t >(data, i);
        case GGUF_TYPE_UINT64:  return number_at<uint64_t>(data, i);
        case GGUF_TYPE_INT64:   return number_at<int64_t >(data, i);
        case GGUF_TYPE_FLOAT32: return number_at<float   >(data, i);
        case GGUF_TYPE_FLOAT64: return number_at<double  >(data, i);
        case GGUF_TYPE_BOOL:    return ((const int8_t *) data)[i] ? "true" : "false";
        default:                return format("unknown type %d", type);
    }
}

std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len) {
    const enum gguf_type type = gguf_get_kv_type(ctx_gguf, i);
    if (type == GGUF_TYPE_STRING) {
        return gguf_get_val_str(ctx_gguf, i);
    }
    if (type != GGUF_TYPE_ARRAY) {
        return gguf_value_to_str(type, gguf_get_val_data(ctx_gguf, i), 0);
    }

    const enum gguf_type elem_type = gguf_get_arr_type(ctx_gguf, i);
    const size_t n = gguf_get_arr_n(ctx_gguf, i);
    const void * data = elem_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx_gguf, i);

    std::string res = "[";
    size_t j = 0;
    for (; j < n && res.size() <= max_len; j++) {
        if (j > 0) {
            res += ", ";
        }
        if (elem_type == GGUF_TYPE_STRING) {
            res += '"';
            for (const char * s = gguf_get_arr_str(ctx_gguf, i, j); *s; s++) {
                if (*s == '\\' || *s == '"') {
                    res += '\\';
                }
                res += *s;
            }
            res += '"';
        } else if (elem_type == GGUF_TYPE_ARRAY) {
            res += "???";
        } else {
            res += gguf_value_to_str(elem_type, data, j);
        }
    }
    if (j == n) {
        res += "]";
    }
    return res;
}
