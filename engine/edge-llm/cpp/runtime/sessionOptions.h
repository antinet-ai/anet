#pragma once

namespace anet_edge_llm
{
namespace rt
{

//! How a runtime session is opened (LLMInferenceRuntime::openSession).
struct SessionOptions
{
    //! Whether the session may execute compact steps. Without it the session neither resolves compact execution
    //! nor reserves anything for it, and reports compact execution as unavailable.
    bool allowCompactExecution{false};
};

} // namespace rt
} // namespace anet_edge_llm
