// LiveStreamService implementation
// Manages stream viewers lifecycle, heartbeat watchdog, and encoder counting.
// Migrated from flow/stream/StreamViewerMng singleton.

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// Forward declaration — full definition in flow/stream/StreamViewer.h (included in .cc)
namespace anet::vision {
class StreamViewer;
using StreamViewerPtr = std::shared_ptr<StreamViewer>;
}  // namespace anet::vision

#include "service/media/ILiveStreamService.h"

namespace anet::vision::service {

class LiveStreamServiceImpl : public ILiveStreamService {
public:
    LiveStreamServiceImpl();
    ~LiveStreamServiceImpl() override;

    void Stop() override;

    anet::vision::util::ErrorEnum DescribeLiveStream(const std::string& channelId, const std::string& algCode,
                                                     LiveStream::LiveStreamInfo& streamInfo) override;
    anet::vision::util::ErrorEnum ViewerCreate(const std::string& channelId, const std::string& algCode) override;
    bool ViewerDelete(const std::string& channelId, const std::string& algCode) override;
    anet::vision::util::ErrorEnum Watch(const std::string& channelId, const std::string& algCode,
                                        const std::shared_ptr<LiveFlvReader>& reader) override;
    void Unwatch(const std::string& channelId, const std::string& algCode,
                 const std::shared_ptr<LiveFlvReader>& reader) override;

    void SetViewCounts(int viewNum) override;

private:
    struct ViewerStartGate {
        std::condition_variable_any cv;
        anet::vision::StreamViewerPtr viewer;
        anet::vision::util::ErrorEnum result{anet::vision::util::ErrorEnum::NotInit};
        size_t participants{1};
        std::string channel_id;
        bool requires_encoder{false};
        bool channel_lease_acquired{false};
        bool finished{false};
        bool cancelled{false};
    };

    int ViewerEncoderCountLocked() const;
    anet::vision::util::ErrorEnum CheckViewable(const std::string& channelId, const std::string& algCode);
    void CheckAliveTasks();
    void PublisherWatchdog();
    std::vector<anet::vision::StreamViewerPtr>::iterator FindViewer(const std::string& channelId,
                                                             const std::string& algCode);

    std::shared_mutex mtx_;
    std::vector<anet::vision::StreamViewerPtr> viewers_;
    std::unordered_map<std::string, std::shared_ptr<ViewerStartGate>> starting_viewers_;
    std::atomic<int> view_counts_{8};

    std::mutex stop_mtx_;
    std::shared_mutex lifecycle_mtx_;
    std::atomic<bool> stopping_{false};
    bool stopped_{false};
    std::atomic<bool> is_running_{false};
    std::mutex watchdog_mtx_;
    std::condition_variable watchdog_cv_;
    std::thread watchdog_thread_;
};

}  // namespace anet::vision::service
