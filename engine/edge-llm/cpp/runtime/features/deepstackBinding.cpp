#include "runtime/features/deepstackBinding.h"

#include "common/bindingNames.h"

namespace anet_edge_llm
{
namespace rt
{

DeepstackBinding::DeepstackBinding(std::vector<Tensor>& realBuffers, Tensor& zeroTarget)
    : mRealBuffers(&realBuffers)
    , mZeroTarget(&zeroTarget)
{
}

void DeepstackBinding::useRealFeatures(TensorMap& map)
{
    int32_t const n = numFeatures();
    for (int32_t idx = 0; idx < n; ++idx)
    {
        map.set(binding_names::formatDeepstackEmbedsName(idx), (*mRealBuffers)[idx]);
    }
    mMode = Mode::kReal;
}

void DeepstackBinding::useZeroTarget(TensorMap& map)
{
    int32_t const n = numFeatures();
    for (int32_t idx = 0; idx < n; ++idx)
    {
        map.set(binding_names::formatDeepstackEmbedsName(idx), *mZeroTarget);
    }
    mMode = Mode::kZero;
}

std::vector<std::string> DeepstackBinding::ownedNames() const
{
    std::vector<std::string> names;
    int32_t const n = numFeatures();
    names.reserve(n);
    for (int32_t idx = 0; idx < n; ++idx)
    {
        names.push_back(binding_names::formatDeepstackEmbedsName(idx));
    }
    return names;
}

std::string DeepstackBinding::currentModeName() const
{
    return mMode == Mode::kReal ? "Real" : "Zero";
}

} // namespace rt
} // namespace anet_edge_llm
