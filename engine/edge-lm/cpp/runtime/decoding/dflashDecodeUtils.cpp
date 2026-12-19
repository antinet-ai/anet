#include "runtime/decoding/dflashDecodeUtils.h"

#include "common/checkMacros.h"
#include "kernels/speculative/ddtreeKernels.h"

#include <string>

namespace anet_edge_lm
{
namespace rt
{
namespace dflash_utils
{

char const* proposalAttentionPolicyName(ProposalAttentionPolicy policy) noexcept
{
    switch (policy)
    {
    case ProposalAttentionPolicy::kBidirectional: return "bidirectional";
    case ProposalAttentionPolicy::kCausal: return "causal";
    }
    return "unknown";
}

char const* blockDraftTreePolicyName(BlockDraftTreePolicy policy) noexcept
{
    switch (policy)
    {
    case BlockDraftTreePolicy::kLinear: return "linear";
    case BlockDraftTreePolicy::kDDTree: return "ddtree";
    }
    return "unknown";
}

int32_t runtimeBlockSize(DeploymentConfig const& deployment)
{
    EDGE_LM_CHECK(deployment.specConfig.has_value(), "cached block draft runtime block size requires specConfig.");
    EDGE_LM_CHECK(deployment.specConfig->draftBlockSize > 0,
        "cached block draft runtime block size requires resolved draftBlockSize.");
    return deployment.specConfig->draftBlockSize;
}

bool shouldUseDDTree(DeploymentConfig const& deployment)
{
    if (!isCachedBlockDraftMode(deployment.specDecodeMode()) || !deployment.specConfig.has_value())
    {
        return false;
    }
    return deployment.specConfig->draftTopK > 1;
}

CachedBlockDraftRuntimeConfig makeCachedBlockDraftRuntimeConfig(DeploymentConfig const& deployment)
{
    EDGE_LM_CHECK(deployment.specConfig.has_value(), "cached block draft runtime config requires specConfig.");
    EDGE_LM_CHECK(deployment.draft.has_value(), "cached block draft runtime config requires a draft engine config.");

    SpecDecodeMode const userMode = deployment.specDecodeMode();
    EDGE_LM_CHECK(isCachedBlockDraftMode(userMode),
        "cached block draft runtime config requires spec_decode_type=dflash, jetspec, or domino; got "
            + std::string(specDecodeModeName(userMode)) + ".");
    EDGE_LM_CHECK(deployment.draft->specDecodeType == userMode,
        "cached block draft base/draft modes must match: base=" + std::string(specDecodeModeName(userMode))
            + ", draft=" + specDecodeModeName(deployment.draft->specDecodeType) + ".");
    EDGE_LM_CHECK(deployment.base.reducedVocabSize == 0,
        std::string(specDecodeModeName(userMode)) + " does not support reduced-vocabulary base engines.");

    auto const& spec = *deployment.specConfig;
    CachedBlockDraftRuntimeConfig cfg;
    cfg.userMode = userMode;
    cfg.proposalAttention = userMode == SpecDecodeMode::kJetSpec ? ProposalAttentionPolicy::kCausal
                                                                 : ProposalAttentionPolicy::kBidirectional;
    cfg.treePolicy = spec.draftTopK > 1 ? BlockDraftTreePolicy::kDDTree : BlockDraftTreePolicy::kLinear;
    cfg.blockSize = runtimeBlockSize(deployment);
    cfg.verifyTokenCount = spec.verifyTokenCount;
    bool const isDFlash2 = userMode == SpecDecodeMode::kDFlash && deployment.base.dflashVersion == DFlashVersion::kV2;
    // DFlash V1/JetSpec/Domino DDTree reads logits rows [anchor, proposals...] of the full block; a DFlash2 draft
    // emits only the blockSize - 1 proposal rows.
    cfg.proposalLen = cfg.treePolicy == BlockDraftTreePolicy::kDDTree && !isDFlash2 ? cfg.blockSize : cfg.blockSize - 1;
    cfg.candidateTopK = spec.draftTopK;
    cfg.maskTokenId = deployment.draft->specDraftMaskTokenId > 0 ? deployment.draft->specDraftMaskTokenId
                                                                 : deployment.base.specDraftMaskTokenId;
    cfg.draftHiddenSize = spec.draftHiddenSize;
    cfg.baseOutputHiddenDim = spec.baseOutputHiddenDim;
    cfg.draftVocabSize = deployment.draft->outputVocabSize;
    if (userMode == SpecDecodeMode::kDomino)
    {
        cfg.correctionHead = BlockDraftCorrectionHead::kDomino;
        cfg.dominoGruHiddenDim = deployment.draft->dominoGruHiddenDim;
        cfg.dominoProjDim = deployment.draft->dominoProjDim;
        cfg.dominoPoolSize = deployment.draft->dominoPoolSize;
    }

    EDGE_LM_CHECK(spec.draftSteps == 1,
        std::string(specDecodeModeName(userMode))
            + " cached block draft supports draftSteps=1 only; one draft forward emits the full block.");
    EDGE_LM_CHECK(cfg.candidateTopK >= 1, "cached block draft runtime config requires candidateTopK >= 1.");
    if (cfg.treePolicy == BlockDraftTreePolicy::kLinear)
    {
        EDGE_LM_CHECK(cfg.verifyTokenCount == cfg.blockSize,
            "cached block draft linear verifyTokenCount must equal blockSize: verifyTokenCount="
                + std::to_string(cfg.verifyTokenCount) + ", blockSize=" + std::to_string(cfg.blockSize) + ".");
        EDGE_LM_CHECK(cfg.proposalLen > 0,
            "cached block draft linear requires verifyTokenCount >= 2 because node 0 is the root.");
    }
    else
    {
        int32_t const maxCandidateTopK
            = isDFlash2 ? deployment.draft->specSelectorTopK : kernel::kDDTreeMaxCandidateTopK;
        EDGE_LM_CHECK(cfg.candidateTopK <= maxCandidateTopK,
            "cached block draft DDTree candidateTopK=" + std::to_string(cfg.candidateTopK) + " exceeds the limit of "
                + std::to_string(maxCandidateTopK) + ".");
    }
    if (userMode == SpecDecodeMode::kJetSpec)
    {
        EDGE_LM_CHECK(deployment.base.specDraftCausalHead && deployment.draft->specDraftCausalHead,
            "JetSpec requires causal proposal attention in both base and draft configs.");
    }
    if (userMode == SpecDecodeMode::kDomino)
    {
        EDGE_LM_CHECK(cfg.dominoGruHiddenDim > 0 && cfg.dominoProjDim > 0 && cfg.dominoPoolSize > 0,
            "Domino requires positive gru_hidden_dim, proj_dim, and pool_size in the draft engine config.");
        EDGE_LM_CHECK(cfg.dominoPoolSize <= cfg.draftVocabSize,
            "Domino pool_size (" + std::to_string(cfg.dominoPoolSize) + ") exceeds the draft vocabulary ("
                + std::to_string(cfg.draftVocabSize) + ").");
        EDGE_LM_CHECK(
            deployment.draft->reducedVocabSize == 0, "Domino does not support reduced-vocabulary draft engines.");
    }
    EDGE_LM_CHECK(cfg.maskTokenId >= 0 && cfg.maskTokenId < deployment.base.vocabSize,
        std::string(specDecodeModeName(userMode)) + " cached block draft mask_token_id ("
            + std::to_string(cfg.maskTokenId) + ") is outside base embedding vocab range [0, "
            + std::to_string(deployment.base.vocabSize) + ").");

    return cfg;
}

} // namespace dflash_utils
} // namespace rt
} // namespace anet_edge_lm
