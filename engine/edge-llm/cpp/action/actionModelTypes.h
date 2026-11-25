#pragma once

#include <string>

namespace anet_edge_llm
{
namespace action
{

//! Enum for supported action / trajectory head model types
enum class ActionModelType
{
    ALPAMAYO1, //!< Alpamayo 1 trajectory prediction (flow-matching head)
    UNKNOWN    //!< Unknown or unsupported action model type
};

} // namespace action
} // namespace anet_edge_llm
