/**
 * @file log.hpp
 * @brief The library's log: one line per message on standard error, which the card worker's
 *        service passes on (specs/0093 CCI-3).
 **/

#pragma once

#include <cstdio>
#include <string>

namespace anet_card_chat
{

inline void log_info(const std::string &component, const std::string &message)
{
    std::fprintf(stderr, "[anet-card-chat] [%s] %s\n", component.c_str(), message.c_str());
}

} // namespace anet_card_chat
