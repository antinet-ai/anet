#pragma once

#include "estdAllocator.h"

#include <vector>

namespace anet_edge_llm::estd
{

template <typename T>
using vector = std::vector<T, allocator<T>>;

} // namespace anet_edge_llm::estd
