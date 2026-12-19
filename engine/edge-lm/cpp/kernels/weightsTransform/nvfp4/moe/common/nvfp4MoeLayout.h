#pragma once

#include <cstdint>

namespace anet_edge_lm
{
namespace kernel
{

enum class Nvfp4MoeFc1Layout : int32_t
{
    kInterleaved64,
    kConcatenated,
};

} // namespace kernel
} // namespace anet_edge_lm
