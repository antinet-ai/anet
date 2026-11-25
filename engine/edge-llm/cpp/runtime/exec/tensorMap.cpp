#include "runtime/exec/tensorMap.h"

namespace anet_edge_llm
{
namespace rt
{

void TensorMap::set(std::string const& name, Tensor& tensor)
{
    mTensors[name] = &tensor;
}

Tensor* TensorMap::get(std::string const& name) const
{
    auto it = mTensors.find(name);
    return it != mTensors.end() ? it->second : nullptr;
}

bool TensorMap::contains(std::string const& name) const
{
    return mTensors.count(name) > 0;
}

std::vector<std::string> TensorMap::allNames() const
{
    std::vector<std::string> names;
    names.reserve(mTensors.size());
    for (auto const& [name, _] : mTensors)
    {
        names.push_back(name);
    }
    return names;
}

} // namespace rt
} // namespace anet_edge_llm
