#pragma once

#ifndef __cplusplus
#error "This header is for C++ only"
#endif

#include <memory>

#include "lm.h"

struct lm_model_deleter {
    void operator()(lm_model * model) { lm_model_free(model); }
};

struct lm_context_deleter {
    void operator()(lm_context * context) { lm_free(context); }
};

struct lm_sampler_deleter {
    void operator()(lm_sampler * sampler) { lm_sampler_free(sampler); }
};

struct lm_adapter_lora_deleter {
    void operator()(lm_adapter_lora * adapter) { lm_adapter_lora_free(adapter); }
};

struct lm_batch_ext_deleter {
    void operator()(lm_batch_ext * batch) { lm_batch_ext_free(batch); }
};

typedef std::unique_ptr<lm_model, lm_model_deleter> lm_model_ptr;
typedef std::unique_ptr<lm_context, lm_context_deleter> lm_context_ptr;
typedef std::unique_ptr<lm_sampler, lm_sampler_deleter> lm_sampler_ptr;
typedef std::unique_ptr<lm_adapter_lora, lm_adapter_lora_deleter> lm_adapter_lora_ptr;
typedef std::unique_ptr<lm_batch_ext, lm_batch_ext_deleter> lm_batch_ext_ptr;
