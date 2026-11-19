#pragma once

#include <memory>
#include <string>

#include "util/LiveFlvHub.h"

namespace anet::vision::network::channel {

/// How a live view started for a reader (specs/0043, LIV-2).
enum class LiveStart {
    kStarted,
    kUnknown,
    kBusy,
    kFailed,
};

/// The camera live views the service channel streams, given to it by the
/// application so the channel stays below the services it carries.
class ILiveViews {
public:
    virtual ~ILiveViews() = default;

    /// Adds `reader` to the live view of a camera and task (none when
    /// `algorithm` is empty); `failure` names the reason when it did not start.
    virtual LiveStart Watch(const std::string& channel, const std::string& algorithm,
                            const std::shared_ptr<LiveFlvReader>& reader, std::string& failure) = 0;

    virtual void Unwatch(const std::string& channel, const std::string& algorithm,
                         const std::shared_ptr<LiveFlvReader>& reader) = 0;
};

}  // namespace anet::vision::network::channel
