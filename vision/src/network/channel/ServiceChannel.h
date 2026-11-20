#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "network/channel/ChannelFrames.h"
#include "network/channel/LiveViews.h"
#include "network/channel/ProcessIdentity.h"
#include "nlohmann/json.hpp"
#include "util/HandedModels.h"
#include "util/HostChanges.h"
#include "util/IRequestDispatcher.h"
#include "util/SealedMedia.h"

namespace anet::vision::network::channel {

inline constexpr std::uint32_t kProtocolVersion = 1;

class ChannelError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ChannelSettings {
    int greeting_timeout_ms{10'000};
    int service_watch_interval_ms{500};
    std::size_t request_threads{4};
    std::size_t request_queue{32};
    std::uint64_t max_packet_bytes{(64ULL << 20) + (1ULL << 20)};
    std::size_t max_streams{256};
    int stream_credit_wait_ms{300'000};
};

/// One byte range of a media request (specs/0038, VSA-10): `first` to
/// `last` inclusive when `suffix` is false, else the last `length` bytes.
struct ByteRange {
    bool suffix{false};
    std::uint64_t first{0};
    std::optional<std::uint64_t> last;
    std::uint64_t length{0};
};

class ServiceChannel {
public:
    using DispatcherFactory = std::function<std::unique_ptr<IRequestDispatcher>()>;
    using ServiceExit       = std::function<void()>;

    static std::unique_ptr<ServiceChannel> Attach(int fd, ChannelSettings settings,
                                                  ServiceExit on_service_exit);

    ~ServiceChannel();
    ServiceChannel(const ServiceChannel&)            = delete;
    ServiceChannel& operator=(const ServiceChannel&) = delete;

    [[nodiscard]] ProcessIdentity Service() const {
        return service_;
    }

    /// The models the service handed over and this worker accepted, taken
    /// once to be installed before any service starts (specs/0032, VMT-9).
    std::vector<util::HandedModel> TakeModels();

    void ReportReady();

    void SendEvent(const std::string& json);

    /// The live views `live` requests read from (specs/0043); set once,
    /// before `Serve`.
    void SetLiveViews(std::shared_ptr<ILiveViews> live_views);

    bool Serve(const DispatcherFactory& make_dispatcher);

    void RequestStop();

private:
    struct Job;
    struct Stream {
        std::uint64_t credit{0};
        bool cancelled{false};
    };

    ServiceChannel(int fd, ChannelSettings settings, ProcessIdentity service, int service_descriptor);

    void WatchService(ServiceExit on_service_exit);
    void ReceiveModels();
    void Write(const Packet& packet);
    void SendMessage(std::uint64_t request, const std::string& message, std::vector<std::string> parts = {});
    void SendFailed(std::uint64_t request, const char* reason);
    void SendAnswer(std::uint64_t request, int status, const std::string& json);
    void RunJobs(IRequestDispatcher& dispatcher);
    void Handle(IRequestDispatcher& dispatcher, Job& job);
    void HandleRequest(IRequestDispatcher& dispatcher, Job& job);
    void HandleMedia(Job& job);
    void HandleLive(Job& job);
    LiveEnd StreamLive(std::uint64_t request, LiveFlvReader& reader);
    void SendFile(std::uint64_t request, int fd, const std::string& name,
                  const std::optional<ByteRange>& range, const std::string& delete_after);
    void StreamFile(std::uint64_t request, int fd, std::uint64_t offset, std::uint64_t length,
                    util::media::Reader* sealed);
    void ReceiveStreamControl(std::uint64_t request, const std::string& type, const nlohmann::json& message);
    // Host changes go to the service and wait for its answer (specs/0039,
    // HHL-6).
    util::host::Outcome AskHost(const nlohmann::json& change, std::optional<std::uint64_t> serving);
    void ReceiveHostDone(const nlohmann::json& message);
    void EndHostWaits();

    int fd_;
    ChannelSettings settings_;
    ProcessIdentity service_;
    int service_descriptor_;
    std::mutex write_mutex_;
    std::atomic<bool> stopping_{false};
    std::thread watch_thread_;
    std::mutex jobs_mutex_;
    std::condition_variable jobs_ready_;
    std::deque<std::unique_ptr<Job>> jobs_;
    bool jobs_closed_{false};
    std::vector<util::HandedModel> models_;
    std::uint64_t piece_bytes_{0};
    std::mutex streams_mutex_;
    std::mutex host_mutex_;
    std::condition_variable host_answered_;
    std::map<std::uint64_t, std::optional<util::host::Outcome>> host_waits_;
    std::uint64_t next_host_ticket_{1};
    bool host_closed_{false};
    std::condition_variable streams_changed_;
    std::map<std::uint64_t, Stream> streams_;
    std::size_t running_streams_{0};
    std::shared_ptr<ILiveViews> live_views_;
};

}  // namespace anet::vision::network::channel
