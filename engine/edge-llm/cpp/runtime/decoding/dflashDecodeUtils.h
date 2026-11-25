#pragma once

#include "runtime/config/deploymentConfig.h"

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{
namespace dflash_utils
{

inline constexpr int32_t kDFlash2MaxSamplingSupport{128};

enum class ProposalAttentionPolicy : int32_t
{
    kBidirectional,
    kCausal,
};

enum class BlockDraftTreePolicy : int32_t
{
    kLinear,
    kDDTree,
};

//! Post-draft correction applied to the block proposals before verification.
enum class BlockDraftCorrectionHead : int32_t
{
    kNone,
    kDomino,
};

struct CachedBlockDraftRuntimeConfig
{
    SpecDecodeMode userMode{SpecDecodeMode::kNONE};
    ProposalAttentionPolicy proposalAttention{ProposalAttentionPolicy::kBidirectional};
    BlockDraftTreePolicy treePolicy{BlockDraftTreePolicy::kLinear};
    int32_t blockSize{0};
    int32_t proposalLen{0};
    int32_t verifyTokenCount{0};
    int32_t candidateTopK{1};
    int32_t maskTokenId{0};
    int32_t draftHiddenSize{0};
    int32_t baseOutputHiddenDim{0};
    int32_t draftVocabSize{0};
    BlockDraftCorrectionHead correctionHead{BlockDraftCorrectionHead::kNone};
    int32_t dominoGruHiddenDim{0};
    int32_t dominoProjDim{0};
    int32_t dominoPoolSize{0};
};

char const* proposalAttentionPolicyName(ProposalAttentionPolicy policy) noexcept;
char const* blockDraftTreePolicyName(BlockDraftTreePolicy policy) noexcept;

CachedBlockDraftRuntimeConfig makeCachedBlockDraftRuntimeConfig(DeploymentConfig const& deployment);

//! Return the DFlash/JetSpec draft block horizon used by runtime draft forward.
//!
//! DeploymentConfig resolves explicit/user-supplied DFlash/JetSpec horizons before the
//! decoder is created, so the runtime reads one consolidated value.
int32_t runtimeBlockSize(DeploymentConfig const& deployment);

//! DFlash/JetSpec uses a linear-tree proposal when draftTopK == 1 and a branching
//! DDTree proposal when draftTopK > 1.
bool shouldUseDDTree(DeploymentConfig const& deployment);

} // namespace dflash_utils
} // namespace rt
} // namespace anet_edge_llm
