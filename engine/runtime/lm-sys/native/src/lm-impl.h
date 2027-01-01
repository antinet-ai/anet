#pragma once

#include "anet.h" // for anet_log_level

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LM_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LM_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LM_ATTRIBUTE_FORMAT(...)
#endif

//
// logging
//

LM_ATTRIBUTE_FORMAT(2, 3)
void lm_log_internal        (anet_log_level level, const char * format, ...);
void lm_log_callback_default(anet_log_level level, const char * text, void * user_data);

// Keeps the error lines this thread logs from now on, whatever the log callback does with them, so
// that a caller can say why a model or a context was refused. Starts with none kept.
void        lm_errors_keep(bool keep);
// The lines kept since the last call, which forgets them.
std::string lm_errors_take();

#define LM_LOG(...)       lm_log_internal(ANET_LOG_LEVEL_NONE , __VA_ARGS__)
#define LM_LOG_INFO(...)  lm_log_internal(ANET_LOG_LEVEL_INFO , __VA_ARGS__)
#define LM_LOG_WARN(...)  lm_log_internal(ANET_LOG_LEVEL_WARN , __VA_ARGS__)
#define LM_LOG_ERROR(...) lm_log_internal(ANET_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LM_LOG_DEBUG(...) lm_log_internal(ANET_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LM_LOG_CONT(...)  lm_log_internal(ANET_LOG_LEVEL_CONT , __VA_ARGS__)

//
// helpers
//

template <typename T>
struct no_init {
    T value;
    no_init() = default;
};

template <typename dst_t, typename src_t>
static inline dst_t lm_cast(src_t v) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        return v;
    } else if constexpr (std::is_same_v<src_t, anet_fp16_t> && std::is_same_v<dst_t, float>) {
        return anet_fp16_to_fp32(v);
    } else if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, anet_fp16_t>) {
        return anet_fp32_to_fp16(v);
    } else {
        static_assert(std::is_same_v<dst_t, void>, "unsupported type combination");
    }
}

static inline anet_tensor * lm_mul_mat_hadamard(
        anet_context * ctx,
        anet_tensor * cur,
        anet_tensor * rot) {
    const auto n = rot->ne[0];

    anet_tensor * res;

    // the FWHT reads F32 or F16 and writes F32, also with BF16 activations
    if (cur->type == ANET_TYPE_BF16) {
        res = anet_reshape_2d(ctx, anet_cast(ctx, cur, ANET_TYPE_F32), n, anet_nelements(cur)/n);
    } else if (!anet_is_contiguous(cur)) {
        res = anet_cont_2d(ctx, cur, n, anet_nelements(cur)/n);
    } else {
        res = anet_reshape_2d(ctx, cur, n, anet_nelements(cur)/n);
    }
    res = anet_mul_mat(ctx, rot, res);
    anet_mul_mat_set_hint(res, ANET_HINT_SRC0_IS_HADAMARD);
    if (res->type != ANET_TYPE_F32) {
        anet_set_type(res, ANET_TYPE_F32);
    }
    res = anet_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// Prefetch the host pages needed to gather these rows.
void lm_prefetch_rows(const anet_tensor * tensor, const int32_t * rows, size_t n_rows);

struct time_meas {
    time_meas(int64_t & t_acc, bool disable = false);
    ~time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

template <typename T>
struct buffer_view {
    T * data;
    size_t size = 0;

    bool has_data() const {
        return data && size > 0;
    }
};

void replace_all(std::string & s, const std::string & search, const std::string & replace);

// TODO: rename to lm_format ?
LM_ATTRIBUTE_FORMAT(1, 2)
std::string format(const char * fmt, ...);

std::string lm_format_tensor_shape(const std::vector<int64_t> & ne);
std::string lm_format_tensor_shape(const struct anet_tensor * t);

// arrays are rendered only until the result is longer than max_len
std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len = SIZE_MAX);

// For what a model file says: a file that breaks it is refused, and the process goes on.
#define LM_FILE_CHECK(condition) \
    do { \
        if (!(condition)) { \
            throw std::runtime_error("the model file breaks a condition of the runtime: " #condition); \
        } \
    } while (0)
