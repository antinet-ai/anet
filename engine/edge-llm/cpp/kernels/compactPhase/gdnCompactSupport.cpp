#include "compactPhaseSupport.h"

#include "common/logger.h"
#include "kernels/gdnKernels/cuteDslGDNRunner.h"

#include <exception>

namespace anet_edge_llm
{

CompactPhaseSupport gatedDeltaNetCompactSupport([[maybe_unused]] int32_t kDim, [[maybe_unused]] int32_t vDim,
    [[maybe_unused]] int32_t smVersion, [[maybe_unused]] bool specVerifyState,
    [[maybe_unused]] bool diffusionState) noexcept
{
#ifdef CUTE_DSL_GDN_ENABLED
    if (specVerifyState || diffusionState)
    {
        return {false, "spec-verify and diffusion layers have no compact execution path"};
    }
    try
    {
        if (!CuteDslGDNRunner::canImplementPackedVarlen(kDim, vDim, smVersion))
        {
            return {false, "no packed-varlen GDN prefill kernel for this SM, SM count and K/V head dims in this build"};
        }
        if (!cuteDslArtifactCarriesSm(smVersion))
        {
            return {false, "the linked CuTe DSL artifact has no kernels for this SM"};
        }
        return {true, nullptr};
    }
    catch (std::exception const& e)
    {
        LOG_WARNING("gated_delta_net: compact capability query failed (%s); compact execution disabled", e.what());
        return {false, "the packed-varlen GDN capability query failed"};
    }
#else
    return {false, "this build has no CuTe DSL GDN kernels"};
#endif
}

} // namespace anet_edge_llm
