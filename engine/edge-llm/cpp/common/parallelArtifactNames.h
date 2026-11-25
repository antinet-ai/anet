#pragma once

#include <cstdint>
#include <string>

namespace anet_edge_llm
{
namespace parallel_artifacts
{

//! Describes one rank's artifact identity.
struct RankArtifactContext
{
    int32_t worldSize{1};  //!< Full parallel world size.
    int32_t globalRank{0}; //!< Global rank within the full parallel world.
};

std::string onnxFileName(RankArtifactContext const& context);

std::string configFileName(RankArtifactContext const& context);

std::string engineFileName(RankArtifactContext const& context);

} // namespace parallel_artifacts
} // namespace anet_edge_llm
