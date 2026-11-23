// What both bridge files share: the error message, the runtime's status text, JSON strings handed
// back to Rust, and architecture names.
#ifndef ANET_NPU_CARD_HELPERS_HPP
#define ANET_NPU_CARD_HELPERS_HPP

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/anet_accel_rt_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace anet_card {

using anet_accel_rt::AnetAccelRTCommon;

inline int fail(int code, char *message, size_t message_size, const std::string &text) {
    if (message != nullptr && message_size > 0) {
        std::snprintf(message, message_size, "%s", text.c_str());
    }
    return code;
}

inline std::string status_text(anet_accel_status status) {
    const char *text = anet_accel_get_status_message(status);
    return std::string(text != nullptr ? text : "unknown status") + " (status " +
           std::to_string(static_cast<int>(status)) + ")";
}

inline void append_json_string(std::string &out, const std::string &value) {
    out.push_back('"');
    for (unsigned char character : value) {
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (character < 0x20) {
                char escaped[8];
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", character);
                out += escaped;
            } else {
                out.push_back(static_cast<char>(character));
            }
        }
    }
    out.push_back('"');
}

inline char *copy_out(const std::string &value) {
    char *copy = static_cast<char *>(std::malloc(value.size() + 1));
    if (copy != nullptr) {
        std::memcpy(copy, value.c_str(), value.size() + 1);
    }
    return copy;
}

inline std::string architecture_name(anet_accel_device_architecture_t architecture) {
    return AnetAccelRTCommon::get_device_arch_str(architecture);
}

} // namespace anet_card

#endif
