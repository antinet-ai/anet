#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

/*!
 * @brief Register an NCCL communicator with the plugin communication registry.
 * @return True if the plugin symbol was found and registration completed.
 */
bool registerNcclCommForAllReducePlugin(int32_t deviceId, void* ncclComm) noexcept;

/*!
 * @brief Unregister an NCCL communicator from the plugin communication registry.
 * @return True if the matching registration was found and removed.
 */
bool unregisterNcclCommForAllReducePlugin(int32_t deviceId, void* ncclComm) noexcept;

} // namespace rt
} // namespace anet_edge_llm
