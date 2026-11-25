#include "sampler/sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace anet_edge_llm
{

bool shouldUseNonGreedySampling(float temperature, int64_t topK, float topP) noexcept
{
    // SamplingParams normalizes near-zero temperatures to greedy top-1 sampling.
    if (temperature >= 0.0F && temperature < 1e-3F)
    {
        return false;
    }

    // topK == 1 forces greedy regardless of other params (only one candidate token)
    if (topK == 1)
    {
        return false;
    }
    return (topK > 1) || (topP < 1.0f - 1e-6f) || (temperature > 1e-3f && std::fabs(temperature - 1.0f) > 1e-3f);
}

bool shouldUseNonGreedySampling(RowSamplingParams const& params) noexcept
{
    return shouldUseNonGreedySampling(params.temperature, params.topK, params.topP);
}

bool operator==(RowSamplingParams const& lhs, RowSamplingParams const& rhs) noexcept
{
    return lhs.temperature == rhs.temperature && lhs.topK == rhs.topK && lhs.topP == rhs.topP;
}

bool operator!=(RowSamplingParams const& lhs, RowSamplingParams const& rhs) noexcept
{
    return !(lhs == rhs);
}

RowSamplingParams makeRowSamplingParams(float temperature, int64_t topK, float topP)
{
    if (topK > std::numeric_limits<int32_t>::max())
    {
        throw std::invalid_argument("top-k does not fit the sampler's int32 top-k");
    }
    return RowSamplingParams{temperature, topK < 0 ? int32_t{0} : static_cast<int32_t>(topK), topP};
}

} // namespace anet_edge_llm
