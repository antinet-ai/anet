/// @file ILiveStreamService.h
/// @brief Live stream service interface — live views of cameras, read as
///        FLV through the service channel (specs/0043).
#pragma once

#include <memory>
#include <string>
#include <system_error>

#include "util/LiveFlvHub.h"
#include "service/media/dto/LiveStreamDto.h"
#include "util/ErrorCode.h"

namespace anet::vision::service {

/// Each viewer is identified by (channelId, algCode) and lives while it has
/// readers.
class ILiveStreamService {
public:
    virtual ~ILiveStreamService() = default;

    /// Permanently stop the watchdog and all viewer workers. Safe to call
    /// repeatedly; no new viewer work is accepted afterwards.
    virtual void Stop() = 0;

    /// Where a browser plays the live view of a camera and task, after the
    /// camera and the task are checked; starts nothing (specs/0043, LIV-7).
    virtual anet::vision::util::ErrorEnum DescribeLiveStream(const std::string& channelId,
                                                             const std::string& algCode,
                                                             LiveStream::LiveStreamInfo& streamInfo) = 0;

    /// Start the viewer of a camera and task, or share the running one, and
    /// count one more reader of it.
    virtual anet::vision::util::ErrorEnum ViewerCreate(const std::string& channelId,
                                                       const std::string& algCode) = 0;

    /// Count one reader fewer; the viewer stops with its last.
    virtual bool ViewerDelete(const std::string& channelId, const std::string& algCode) = 0;

    /// Add a reader to the viewer of a camera and task, starting the viewer
    /// for the first (specs/0043, LIV-3).
    virtual anet::vision::util::ErrorEnum Watch(const std::string& channelId, const std::string& algCode,
                                                const std::shared_ptr<LiveFlvReader>& reader) = 0;

    /// Remove a reader; the viewer stops with its last (LIV-5).
    virtual void Unwatch(const std::string& channelId, const std::string& algCode,
                         const std::shared_ptr<LiveFlvReader>& reader) = 0;

    // ── Preview Channel Control ──

    /// Set the maximum number of concurrent preview channels.
    /// @param viewNum Maximum viewer count.
    virtual void SetViewCounts(int viewNum) = 0;
};

// Dependency injection

}  // namespace anet::vision::service
