#pragma once

#include "lm.h"

#include "anet-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// lm_adapter_cvec
//

struct lm_adapter_cvec {
    anet_tensor * tensor_for(int il) const;

    anet_tensor * apply_to(anet_context * ctx, anet_tensor * cur, int  il) const;

    bool apply(
            const lm_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

private:
    bool init(const lm_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<anet_context_ptr> ctxs;
    std::vector<anet_backend_buffer_ptr> bufs;

    std::vector<anet_tensor *> tensors; // per layer
};

using lm_adapter_cvec_ptr = std::shared_ptr<lm_adapter_cvec>;

//
// lm_adapter_lora
//

struct lm_adapter_lora_weight {
    anet_tensor * a = nullptr;
    anet_tensor * b = nullptr;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    lm_adapter_lora_weight() = default;
    lm_adapter_lora_weight(anet_tensor * a, anet_tensor * b) : a(a), b(b) {}
};

struct lm_adapter_lora {
    lm_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, lm_adapter_lora_weight> ab_map;

    std::vector<anet_context_ptr> ctxs;
    std::vector<anet_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<lm_token> alora_invocation_tokens;

    explicit lm_adapter_lora(lm_model * model) : model(model) {}
    ~lm_adapter_lora() = default;

    lm_adapter_lora_weight * get_weight(anet_tensor * w);

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using lm_adapter_loras = std::unordered_map<lm_adapter_lora *, float>;
using lm_adapter_loras_ptr = std::unique_ptr<lm_adapter_loras>;
