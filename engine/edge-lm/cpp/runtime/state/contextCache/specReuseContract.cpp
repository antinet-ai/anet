#include "runtime/state/contextCache/specReuseContract.h"

#include "common/checkMacros.h"

#include <cstdint>
#include <limits>

namespace anet_edge_lm::rt
{

std::optional<SpecReuseContract> resolveSpecReuseContract(DeploymentConfig const& deployment)
{
    EDGE_LM_CHECK(deployment.base.specDecodeType == SpecDecodeMode::kNONE
            || (deployment.draft.has_value() && deployment.specConfig.has_value()),
        "Speculative context reuse requires draft and speculative deployment configuration.");

    SpecReuseContract contract;
    switch (deployment.base.specDecodeType)
    {
    case SpecDecodeMode::kNONE: return std::nullopt;
    case SpecDecodeMode::kMTP:
        contract = SpecReuseContract{/*ownsPagedSpecState=*/true, /*futureDependencyTokens=*/1};
        break;
    case SpecDecodeMode::kEAGLE:
        contract = SpecReuseContract{/*ownsPagedSpecState=*/true, /*futureDependencyTokens=*/1};
        break;
    case SpecDecodeMode::kGemma4MTP:
        // The assistant mutates only target-owned KV lengths and owns no page pool.
        contract = SpecReuseContract{/*ownsPagedSpecState=*/false, /*futureDependencyTokens=*/0};
        break;
    case SpecDecodeMode::kDFlash:
    case SpecDecodeMode::kJetSpec:
    case SpecDecodeMode::kDomino:
        contract = SpecReuseContract{/*ownsPagedSpecState=*/true, /*futureDependencyTokens=*/0};
        break;
    case SpecDecodeMode::kDSpark:
        contract = SpecReuseContract{/*ownsPagedSpecState=*/true, /*futureDependencyTokens=*/0};
        break;
    default: EDGE_LM_CHECK(false, "resolveSpecReuseContract: unhandled SpecDecodeMode");
    }

    return contract;
}

int32_t replayPages(SpecReuseContract const& contract, int32_t pageSize)
{
    EDGE_LM_CHECK(pageSize > 0, "Context cache page size must be positive");
    EDGE_LM_CHECK(
        contract.futureDependencyTokens >= 0, "Context cache speculative future dependency must be non-negative");
    return (contract.futureDependencyTokens + pageSize - 1) / pageSize;
}

} // namespace anet_edge_lm::rt
