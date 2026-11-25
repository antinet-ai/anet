#include "compactPhaseSupport.h"

#include "common/logger.h"
#include "kernels/mamba/cuteDslSSDRunner.h"

#include <exception>

namespace anet_edge_llm
{

CompactPhaseSupport mamba2SsdCompactSupport([[maybe_unused]] int32_t headDim, [[maybe_unused]] int32_t stateDim,
    [[maybe_unused]] int32_t smVersion, bool specVerifyState) noexcept
{
    if (specVerifyState)
    {
        return {false, "spec-verify layers have no compact execution path"};
    }
#ifdef CUTE_DSL_SSD_ENABLED
    try
    {
        if (CuteDslSSDRunner::canImplementPacked(headDim, stateDim, smVersion)
            || CuteDslSSDRunner::canImplementPackedStatePool(headDim, stateDim, smVersion))
        {
            return {true, nullptr};
        }
        return {false, "no packed SSD prefill kernel for this SM, head dim and state size in this build"};
    }
    catch (std::exception const& e)
    {
        LOG_WARNING("update_ssm_state: packed SSD capability query failed (%s); compact execution disabled", e.what());
        return {false, "the packed SSD capability query failed"};
    }
#else
    return {false, "this build has no CuTe DSL SSD kernels"};
#endif
}

} // namespace anet_edge_llm
