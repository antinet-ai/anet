#include "common/parallelArtifactNames.h"
#include "common/checkMacros.h"

namespace anet_edge_lm
{
namespace parallel_artifacts
{

namespace
{

bool isParallel(RankArtifactContext const& context) noexcept
{
    return context.worldSize > 1;
}

void validateContext(RankArtifactContext const& context)
{
    EDGE_LM_CHECK(context.worldSize > 0, "Artifact world size must be positive.");
    EDGE_LM_CHECK(context.globalRank >= 0 && context.globalRank < context.worldSize,
        "Artifact global rank must be within [0, worldSize).");
}

std::string worldSuffix(RankArtifactContext const& context)
{
    validateContext(context);
    if (!isParallel(context))
    {
        return "";
    }
    return "_world" + std::to_string(context.worldSize);
}

std::string worldRankSuffix(RankArtifactContext const& context)
{
    validateContext(context);
    if (!isParallel(context))
    {
        return "";
    }
    return "_world" + std::to_string(context.worldSize) + "_rank" + std::to_string(context.globalRank);
}

} // namespace

std::string onnxFileName(RankArtifactContext const& context)
{
    return "model" + worldRankSuffix(context) + ".onnx";
}

std::string configFileName(RankArtifactContext const& context)
{
    return "config" + worldSuffix(context) + ".json";
}

std::string engineFileName(RankArtifactContext const& context)
{
    return "llm" + worldRankSuffix(context) + ".engine";
}

} // namespace parallel_artifacts
} // namespace anet_edge_lm
