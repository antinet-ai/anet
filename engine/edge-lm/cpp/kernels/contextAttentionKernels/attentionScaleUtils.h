#pragma once

#include "common/checkMacros.h"

#include <cmath>
#include <cstdint>
#include <optional>

namespace anet_edge_lm
{

//! Validate an absolute QK^T multiplier.
inline void validateAttentionScale(float attentionScale)
{
    EDGE_LM_CHECK(std::isfinite(attentionScale) && attentionScale > 0.0F,
        "Attention scale must be finite and greater than zero.");
}

//! Resolve an optional absolute QK^T multiplier, preserving the default.
inline float resolveAttentionScale(std::optional<float> attentionScale, int32_t headSize)
{
    if (!attentionScale.has_value())
    {
        EDGE_LM_CHECK(headSize > 0, "Attention head size must be greater than zero when attention scale is absent.");
        attentionScale = 1.0F / std::sqrt(static_cast<float>(headSize));
    }

    validateAttentionScale(*attentionScale);
    return *attentionScale;
}

} // namespace anet_edge_lm
