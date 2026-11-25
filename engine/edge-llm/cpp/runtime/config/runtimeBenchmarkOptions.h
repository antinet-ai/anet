#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

//! Optional experiment controls. Defaults preserve normal request semantics.
struct RuntimeBenchmarkOptions
{
    int32_t maxDecodeRounds{0};         //!< Zero leaves the request token/EOS budget in control.
    int32_t forcedAcceptanceLength{-1}; //!< Total accepted tokens including the bonus; -1 uses natural acceptance.
    bool gpuTiming{true}; //!< CUDA-event stage timing while profiling; acceptance records do not depend on it.

    bool enabled() const noexcept
    {
        return maxDecodeRounds > 0 || forcedAcceptanceLength > 0;
    }
};

} // namespace rt
} // namespace anet_edge_llm
