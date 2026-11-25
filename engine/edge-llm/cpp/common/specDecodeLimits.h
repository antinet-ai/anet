#pragma once

#include <cstdint>

namespace anet_edge_llm
{

//! Verification tokens (tree nodes, root included) one speculative-decoding step may send through the base engine.
//! Every tree component is sized to it: the DDTree builder's node budget, the MTP / DSpark tree checks in
//! DeploymentConfig, the speculative tree kernels (one thread per node, a packed N / 32-word mask per node), and the
//! decode attention kernels' tree-mask width (ceil(N / 32) int32 words per query row).
//! Raising it means re-validating all of them; the kernels do not check it on their own.
constexpr int32_t kMAX_SPEC_VERIFY_TREE_TOKENS{128};

} // namespace anet_edge_llm
