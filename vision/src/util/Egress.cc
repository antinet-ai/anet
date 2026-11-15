#include "util/Egress.h"

#include <chrono>
#include <map>
#include <mutex>
#include <utility>

#include "util/Log.h"

namespace anet::vision::util::egress {
namespace {

    using Clock = std::chrono::steady_clock;

    constexpr std::size_t kMaxTrackedHosts = 1024;

    struct Use {
        Clock::time_point reported;
        std::uint64_t pending{0};
    };

    struct State {
        std::mutex mutex;
        std::set<Kind> allowed;
        std::string discovery_interface;
        Sink sink;
        std::map<std::pair<Kind, std::string>, Use> uses;
        std::map<Kind, Clock::time_point> refusals_logged;
        Clock::duration report_interval{std::chrono::minutes(1)};
    };

    State& Global() {
        static State state;
        return state;
    }

    constexpr std::pair<Kind, std::string_view> kNames[] = {
        {Kind::kCamera, "camera"},
        {Kind::kMqtt, "mqtt"},
        {Kind::kWebhook, "webhook"},
        {Kind::kRemoteModel, "remote_model"},
        {Kind::kFileServer, "file_server"},
        {Kind::kImageDownload, "image_download"},
        {Kind::kAudioDevices, "audio_devices"},
        {Kind::kPing, "ping"},
        {Kind::kOnvifDiscovery, "onvif_discovery"},
    };

}  // namespace

std::string_view Name(Kind kind) {
    for (const auto& [known, name] : kNames) {
        if (known == kind) {
            return name;
        }
    }
    return "unknown";
}

std::optional<Kind> FromName(std::string_view name) {
    for (const auto& [kind, known] : kNames) {
        if (known == name) {
            return kind;
        }
    }
    return std::nullopt;
}

void Configure(std::set<Kind> allowed, std::string discovery_interface) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.allowed             = std::move(allowed);
    state.discovery_interface = std::move(discovery_interface);
}

void SetSink(Sink sink) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.sink = std::move(sink);
}

bool Allowed(Kind kind) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    return kind == Kind::kCamera || state.allowed.count(kind) != 0;
}

bool Permit(Kind kind, const std::string& host) {
    auto& state = Global();
    Sink sink;
    std::uint64_t uses = 0;
    const auto now     = Clock::now();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (kind != Kind::kCamera && state.allowed.count(kind) == 0) {
            auto& logged = state.refusals_logged[kind];
            if (logged == Clock::time_point{} || now - logged >= state.report_interval) {
                logged = now;
                LOG_WARN("Refused an outbound {} connection: the site has not switched it on", Name(kind));
            }
            return false;
        }
        const auto key = std::make_pair(kind, host);
        auto found     = state.uses.find(key);
        if (found == state.uses.end() && state.uses.size() >= kMaxTrackedHosts) {
            uses = 1;
        } else if (found == state.uses.end()) {
            state.uses.emplace(key, Use{now, 0});
            uses = 1;
        } else if (now - found->second.reported >= state.report_interval) {
            uses                   = found->second.pending + 1;
            found->second.pending  = 0;
            found->second.reported = now;
        } else {
            ++found->second.pending;
        }
        sink = state.sink;
    }
    if (uses > 0 && sink) {
        sink(Name(kind), host, uses);
    }
    return true;
}

void FlushDue() {
    auto& state = Global();
    std::vector<std::pair<std::pair<Kind, std::string>, std::uint64_t>> due;
    Sink sink;
    const auto now = Clock::now();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        for (auto& [key, use] : state.uses) {
            if (use.pending > 0 && now - use.reported >= state.report_interval) {
                due.emplace_back(key, use.pending);
                use.pending  = 0;
                use.reported = now;
            }
        }
        sink = state.sink;
    }
    if (!sink) {
        return;
    }
    for (const auto& [key, uses] : due) {
        sink(Name(key.first), key.second, uses);
    }
}

std::string HostOf(const std::string& url) {
    auto rest         = std::string_view(url);
    const auto scheme = rest.find("://");
    if (scheme == std::string_view::npos) {
        return url;
    }
    rest.remove_prefix(scheme + 3);
    rest          = rest.substr(0, rest.find_first_of("/?#"));
    const auto at = rest.rfind('@');
    if (at != std::string_view::npos) {
        rest.remove_prefix(at + 1);
    }
    if (!rest.empty() && rest.front() == '[') {
        return std::string(rest.substr(0, rest.find(']') + 1));
    }
    return std::string(rest.substr(0, rest.find(':')));
}

std::string DiscoveryInterface() {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.discovery_interface;
}

void SetReportIntervalForTest(std::chrono::milliseconds interval) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.report_interval = interval;
    state.uses.clear();
}

std::string Refusal(Kind kind) {
    return "Refused: outbound " + std::string(Name(kind)) +
           " connections are switched off; a ConfigureAdmin switches them on with `anet vision egress set`";
}

}  // namespace anet::vision::util::egress
