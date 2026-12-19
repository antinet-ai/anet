/**
 * @file static_config.hpp
 * @brief Configuration available at compile time
 **/

#pragma once

#include <chrono>

namespace anet_card_chat
{
namespace config
{

constexpr auto ANET_CARD_CHAT_DEFAULT_KEEP_ALIVE = std::chrono::minutes(5);

} // namespace config
} // namespace anet_card_chat
