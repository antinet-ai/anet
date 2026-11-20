#include "service/gb28181/impl/Gb28181SourceServiceImpl.h"

#include <algorithm>
#include <cctype>
#include <chrono>

#include "media/PsStreamHub.h"
#include "service/detail/ServiceRegistry.h"
#include "service/gb28181/IGb28181Management.h"
#include "service/gb28181/impl/GbSipProtocol.h"

namespace anet::vision::service {

namespace {
    constexpr const char* kScheme = "gb28181://";
    // A stream that delivered bytes this recently counts as connected.
    constexpr auto kRecentMedia = std::chrono::seconds(5);

    bool IsDeviceId(const std::string& value) {
        return value.size() == 20 &&
               std::all_of(value.begin(), value.end(), [](unsigned char ch) { return std::isdigit(ch); });
    }
}  // namespace

bool Gb28181SourceServiceImpl::Resolve(const std::string& source, Gb28181Source& resolved) const {
    std::string device_id = source;
    if (device_id.rfind(kScheme, 0) == 0) {
        device_id.erase(0, std::char_traits<char>::length(kScheme));
    }
    if (!IsDeviceId(device_id) || gb::IsAudioChannel(device_id)) {
        return false;
    }

    resolved.deviceId   = device_id;
    resolved.logicalUrl = std::string(kScheme) + device_id;
    // The demuxer reads the worker's own receiver for this scheme.
    resolved.mediaUrl = resolved.logicalUrl;
    return true;
}

bool Gb28181SourceServiceImpl::IsStreamActive(const std::string& source) {
    Gb28181Source resolved;
    if (!Resolve(source, resolved)) {
        return false;
    }
    auto& registry = ServiceRegistry::Instance();
    if (registry.Has<IGb28181Management>())
        registry.Get<IGb28181Management>().Ensure(resolved.deviceId);
    return media::PsStreamHub::Instance().Receiving(resolved.deviceId, kRecentMedia);
}

}  // namespace anet::vision::service
