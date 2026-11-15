#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "network/channel/ChannelFrames.h"
#include "network/channel/ProcessIdentity.h"
#include "util/HandedModels.h"
#include "util/IRequestDispatcher.h"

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
    std::uint64_t max_answer_file_bytes{64ULL << 20};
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

    bool Serve(const DispatcherFactory& make_dispatcher);

    void RequestStop();

private:
    struct Job;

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
    void SendFile(std::uint64_t request, int fd, const std::string& name);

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
};

}  // namespace anet::vision::network::channel
