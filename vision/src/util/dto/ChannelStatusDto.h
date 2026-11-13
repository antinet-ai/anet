#pragma once

#include <chrono>

namespace anet::vision::service::camera {

enum class AlgDemuxStatus {
    AlgDemuxInit,
    AlgDemuxInvalidUrl,
    AlgDemuxOpened,
    AlgDemuxOpenFailed,
    AlgDemuxOpenUnauthorized,
    AlgDemuxReading,
    AlgDemuxReadEnd,
    AlgDemuxReadFailed,
    AlgDemuxClosed
};

struct AlgDemuxStatusInfo {
    AlgDemuxStatus status;
    std::chrono::steady_clock::time_point timePoint;
};

}  // namespace anet::vision::service::camera
