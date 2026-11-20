// Receive policy for the multicast discovery responder (specs/0044, GBR-8).
#pragma once

#include <chrono>
#include <cstddef>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace anet::vision::service::detail {

enum class MulticastReceiveAction {
    kRetry,
    kRestartSocket,
};

MulticastReceiveAction ClassifyMulticastReceiveError(int error_code);

/// Only `probe` is answered; every other command is ignored.
bool IsProductionDiscoveryCommandAllowed(std::string_view command);

/// At most one answer per sender per second and `kAnswersPerSecond` in all.
class ProbeRateLimit {
public:
    using Clock = std::chrono::steady_clock;

    static constexpr std::size_t kAnswersPerSecond = 20;

    bool Admit(const std::string& sender, Clock::time_point now);

private:
    std::map<std::string, Clock::time_point> last_by_sender_;
    Clock::time_point window_start_{};
    std::size_t answers_in_window_{0};
};

/// The probe's answer: the interface it arrived on, the device model and the
/// software version, nothing else.
nlohmann::json ProbeAnswer(const std::string& request_id, const std::string& interface_name,
                           const std::string& interface_address, const std::string& device_model,
                           const std::string& software_version);

}  // namespace anet::vision::service::detail
