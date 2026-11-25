#include "safety_inference/trt_runner/safetyGraphInitialization.h"

// Compile/link probe only: do not initialize CUDA or DLI on the CPU build runner.
int main()
{
    auto* volatile initialize = &anet_edge_llm::safety::createSafetyGraph;
    auto* volatile creator = &getSafetyPluginCreator;
    return initialize != nullptr && creator != nullptr ? 0 : 1;
}
