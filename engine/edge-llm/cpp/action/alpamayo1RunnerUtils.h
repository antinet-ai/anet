#pragma once

#include <tuple>
#include <utility>

namespace anet_edge_llm
{
namespace rt
{

/*! \brief Past trajectory point (x, y, z) for Alpamayo 1 input */
using PastTrajectoryPoint = std::tuple<float, float, float>;

//! Chat-template / tokenizer strings for trajectory history blocks (pads replaced after tokenization).
inline constexpr char kTrajHistoryStartStr[] = "<|traj_history_start|>";
inline constexpr char kTrajHistoryPadStr[] = "<|traj_history|>";
inline constexpr char kTrajHistoryEndStr[] = "<|traj_history_end|>";

/*! \brief Future trajectory waypoint (accel, kappa) produced by action/diffusion head */
using FutureTrajectoryPoint = std::pair<float, float>;

} // namespace rt
} // namespace anet_edge_llm
