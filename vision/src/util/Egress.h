#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace anet::vision::util::egress {

/// The kinds of connection that leave the machine (specs/0033, VEG-1).
/// Cameras are switched on by adding them; every other kind only by the
/// site's egress set.
enum class Kind {
    kCamera,
    kMqtt,
    kWebhook,
    kRemoteModel,
    kFileServer,
    kImageDownload,
    kAudioDevices,
    kPing,
    kOnvifDiscovery,
};

std::string_view Name(Kind kind);
std::optional<Kind> FromName(std::string_view name);

using Sink = std::function<void(std::string_view kind, const std::string& host, std::uint64_t uses)>;

/// Set once from the hello, before any service starts.
void Configure(std::set<Kind> allowed, std::string discovery_interface);
void SetSink(Sink sink);

/// Whether the site switched `kind` on, without counting a use.
[[nodiscard]] bool Allowed(Kind kind);

/// Whether a connection of `kind` to `host` may open; counts the use and
/// reports it at its first use and then at most once a minute (VEG-3, VEG-4).
[[nodiscard]] bool Permit(Kind kind, const std::string& host);

/// Reports the uses counted since a report more than a minute old.
void FlushDue();

/// The host of a URL (`scheme://user:pass@host:port/path`), or the text
/// itself when it holds no scheme.
std::string HostOf(const std::string& url);

/// The interface ONVIF discovery may probe on, empty when none is named.
std::string DiscoveryInterface();

std::string Refusal(Kind kind);

/// Shortens the minute between reports so a test can see a second one.
void SetReportIntervalForTest(std::chrono::milliseconds interval);

}  // namespace anet::vision::util::egress
