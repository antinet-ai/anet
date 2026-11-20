#include <chrono>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "nlohmann/json.hpp"
#include "platform/NetCardOp.h"
#include "platform/SystemReboot.h"
#include "platform/SystemTime.h"
#include "platform/WatchDog.h"
#include "service/event/impl/ChannelEventNotifierImpl.h"
#include "util/ErrorCode.h"
#include "util/HostChanges.h"
#include "util/RefusedFeatures.h"
#include "util/UuidUtil.h"

using namespace anet::vision;
namespace fs = std::filesystem;

namespace {

std::string ReadWhole(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

platform::NetCardInfo StaticCard(const char* name) {
    platform::NetCardInfo card;
    card.eth_name = name;
    card.dhcp     = 0;
    card.ip_addr  = "192.0.2.10";
    card.net_mask = "255.255.255.0";
    card.gateway  = "192.0.2.1";
    card.dnss     = {"192.0.2.53"};
    return card;
}

}  // namespace

TEST_CASE("Host-changing platform functions ask the service and change nothing themselves",
          "[platform][host-helper]") {
    std::vector<nlohmann::json> asked;
    std::vector<std::optional<std::uint64_t>> serving;
    bool answer_done = true;
    util::host::Install([&](const nlohmann::json& change, std::optional<std::uint64_t> request) {
        asked.push_back(change);
        serving.push_back(request);
        return answer_done ? util::host::Outcome{true, ""} : util::host::Outcome{false, "not allowed here"};
    });
    struct Uninstall {
        ~Uninstall() {
            util::host::Install(nullptr);
        }
    } uninstall;

    SECTION("network cards and name servers") {
        const fs::path resolver = "/etc/resolv.conf";
        const auto before       = ReadWhole(resolver);
        {
            util::host::ServingScope scope(42);
            REQUIRE(platform::DoNetCard(StaticCard(platform::kNetworkMainEthName)).error_code ==
                    util::ErrorEnum::Success);
        }
        REQUIRE(asked.back() == nlohmann::json{{"change", "address"},
                                               {"interface", "eth0"},
                                               {"dhcp", false},
                                               {"address", "192.0.2.10"},
                                               {"prefix", 24},
                                               {"gateway", "192.0.2.1"}});
        REQUIRE(serving.back() == std::optional<std::uint64_t>(42));
        REQUIRE(platform::DnsEffect({"192.0.2.53", "192.0.2.54"}).error_code == util::ErrorEnum::Success);
        REQUIRE(asked.back() == nlohmann::json{{"change", "dns"},
                                               {"interface", "eth0"},
                                               {"servers", {"192.0.2.53", "192.0.2.54"}}});
        REQUIRE_FALSE(serving.back().has_value());
        REQUIRE(ReadWhole(resolver) == before);

        answer_done       = false;
        const auto result = platform::DoNetCard(StaticCard(platform::kNetworkMainEthName));
        REQUIRE(result.error_code == util::ErrorEnum::Failed);
        REQUIRE(result.message == "not allowed here");
        auto broken      = StaticCard(platform::kNetworkMainEthName);
        broken.net_mask  = "255.0.255.0";
        const auto count = asked.size();
        REQUIRE(platform::DoNetCard(broken).error_code == util::ErrorEnum::InvalidParam);
        REQUIRE(asked.size() == count);
    }

    SECTION("system time") {
        const auto before = std::time(nullptr);
        REQUIRE(platform::SetSystemTime(1'800'000'000'123) == util::ErrorEnum::Success);
        REQUIRE(asked.back() == nlohmann::json{{"change", "time"}, {"unix_seconds", 1'800'000'000}});
        REQUIRE(std::time(nullptr) >= before);
        REQUIRE(std::time(nullptr) < 1'800'000'000);
    }

    SECTION("reboot and factory reset") {
        const auto base = fs::temp_directory_path() / ("anet-vision-reset-" + util::GenerateUUID());
        fs::create_directories(base / "data");
        fs::create_directories(base / "model-guard");
        std::ofstream(base / "data" / "cleared.txt") << "cleared";
        std::ofstream(base / "model-guard" / "kept.txt") << "kept";
        {
            platform::RebootManager manager;
            manager.Reset("factory reset", base.string());
        }
        REQUIRE_FALSE(fs::exists(base / "data"));
        REQUIRE(ReadWhole(base / "model-guard" / "kept.txt") == "kept");
        REQUIRE(asked.back() == nlohmann::json{{"change", "reboot"}, {"reason", "factory reset"}});
        fs::remove_all(base);
    }

    SECTION("the hardware watchdog stays the host's") {
        REQUIRE_FALSE(refused::kHostChangesAllowed);
        platform::WatchDog watchdog;
        REQUIRE_FALSE(watchdog.Start());
        REQUIRE(asked.empty());
    }
}

TEST_CASE("The channel event notifier hands events to the service and opens no listener",
          "[EventNotifier][service-channel]") {
    REQUIRE_THROWS_AS(service::ChannelEventNotifierImpl(service::ChannelEventNotifierImpl::EventSink{}),
                      std::invalid_argument);

    std::mutex mutex;
    std::condition_variable delivered;
    std::vector<std::string> events;
    service::ChannelEventNotifierImpl notifier([&](const std::string& json) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(json);
        delivered.notify_all();
    });

    REQUIRE_FALSE(notifier.InitializeWebSocket("127.0.0.1", 0));

    CMsgOnEventsReq event;
    event.messageId = "message-1";
    event.taskId    = "task-1";
    notifier.WebSocketEventPush(event);
    {
        std::unique_lock<std::mutex> lock(mutex);
        REQUIRE(delivered.wait_for(lock, std::chrono::seconds(5), [&]() { return !events.empty(); }));
    }
    const auto pushed = nlohmann::json::parse(events.front());
    REQUIRE(pushed["messageId"] == "message-1");
    REQUIRE(pushed["taskId"] == "task-1");

    notifier.ShutdownWebSocket();
    notifier.WebSocketEventPush(event);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::lock_guard<std::mutex> lock(mutex);
    REQUIRE(events.size() == 1);
}
