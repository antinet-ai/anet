// Receive policy for the multicast discovery responder (specs/0044, GBR-8).

#include "service/network/impl/DeviceDiscoveryReceivePolicy.h"

#include <cerrno>

namespace anet::vision::service::detail {

MulticastReceiveAction ClassifyMulticastReceiveError(int error_code) {
    if (error_code == EAGAIN || error_code == EINTR) {
        return MulticastReceiveAction::kRetry;
    }
#if EWOULDBLOCK != EAGAIN
    if (error_code == EWOULDBLOCK) {
        return MulticastReceiveAction::kRetry;
    }
#endif
    return MulticastReceiveAction::kRestartSocket;
}

bool IsProductionDiscoveryCommandAllowed(std::string_view command) {
    return command == "probe";
}

bool ProbeRateLimit::Admit(const std::string& sender, Clock::time_point now) {
    constexpr auto kSecond = std::chrono::seconds(1);
    if (now - window_start_ >= kSecond) {
        window_start_      = now;
        answers_in_window_ = 0;
        // Senders not heard from within the second need no entry any more,
        // which keeps the table as small as the senders of one second.
        for (auto it = last_by_sender_.begin(); it != last_by_sender_.end();)
            it = now - it->second >= kSecond ? last_by_sender_.erase(it) : std::next(it);
    }
    if (answers_in_window_ >= kAnswersPerSecond) {
        return false;
    }
    const auto found = last_by_sender_.find(sender);
    if (found != last_by_sender_.end() && now - found->second < kSecond) {
        return false;
    }
    last_by_sender_[sender] = now;
    ++answers_in_window_;
    return true;
}

nlohmann::json ProbeAnswer(const std::string& request_id, const std::string& interface_name,
                           const std::string& interface_address, const std::string& device_model,
                           const std::string& software_version) {
    return {{"cmd", "probe"},
            {"type", "ack"},
            {"reqId", request_id},
            {"resCode", 0},
            {"resMsg", "Success"},
            {"resData",
             {{"netCardList", {{{"ethName", interface_name}, {"ipAddr", interface_address}}}},
              {"devInfoList",
               {{{"key", "deviceType"}, {"name", "Device model"}, {"value", device_model}},
                {{"key", "softwareVersion"}, {"name", "Software version"}, {"value", software_version}}}}}}};
}

}  // namespace anet::vision::service::detail
