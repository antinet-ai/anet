#pragma once

#include <string>

namespace anet::vision::service {

struct Gb28181Source {
    std::string deviceId;
    std::string logicalUrl;
    std::string mediaUrl;
};

/// Maps a GB28181 channel identity onto the stream the worker receives for it
/// (specs/0044, GBR-4).
class IGb28181SourceService {
public:
    virtual ~IGb28181SourceService() = default;

    virtual bool Resolve(const std::string& source, Gb28181Source& resolved) const = 0;
    virtual bool IsStreamActive(const std::string& source)                         = 0;
};

}  // namespace anet::vision::service
