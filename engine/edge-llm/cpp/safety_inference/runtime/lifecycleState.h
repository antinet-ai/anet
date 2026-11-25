#pragma once

namespace anet_edge_llm::safety
{

//! Shared per-runtime lifecycle that gates permitted operations; calls are externally serialized.
//! SafetyStatus carries each operation's result and fatal flag; fatal errors make this lifecycle terminal.
enum class LifecycleState
{
    kINITIALIZATION,
    kOPERATIONAL,
    kCLOSED, //!< Execution is closed; outstanding owned resources may finish healthy teardown.
    kFAILED, //!< Terminal lifecycle; SafetyStatus retains the error category and diagnostic.
};

} // namespace anet_edge_llm::safety
