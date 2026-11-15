#include <chrono>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "linkage/AlarmOutputController.h"
#include "nlohmann/json.hpp"
#include "platform/NetCardOp.h"
#include "platform/SystemReboot.h"
#include "platform/SystemTime.h"
#include "platform/WatchDog.h"
#include "service/event/impl/ChannelEventNotifierImpl.h"
#include "util/ErrorCode.h"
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

TEST_CASE("Host-changing platform functions are refused until specs/0039", "[platform][refused]") {
    REQUIRE_FALSE(refused::kHostChangesAllowed);
    REQUIRE(std::string(refused::kHostChanges).find("specs/0039") != std::string::npos);

    SECTION("network cards") {
        const auto result = platform::DoNetCard(StaticCard(platform::kNetworkMainEthName));
        REQUIRE(result.error_code == util::ErrorEnum::RefusedUntilLaterSpec);
        REQUIRE(result.message == refused::kHostChanges);
        REQUIRE(platform::DoNetCards(StaticCard(platform::kNetworkMainEthName),
                                     StaticCard(platform::kNetworkSubEthName)) == -1);
    }

    SECTION("name servers") {
        const fs::path resolver = "/etc/resolv.conf";
        const auto before       = ReadWhole(resolver);
        platform::DnsEffect({"192.0.2.53", "192.0.2.54"});
        REQUIRE(ReadWhole(resolver) == before);
    }

    SECTION("system time") {
        const auto before = std::time(nullptr);
        REQUIRE(platform::SetSystemTime(0) == util::ErrorEnum::RefusedUntilLaterSpec);
        REQUIRE(std::time(nullptr) >= before);
    }

    SECTION("reboot and factory reset") {
        const auto base = fs::temp_directory_path() / ("anet-vision-reset-" + util::GenerateUUID());
        fs::create_directories(base / "data");
        std::ofstream(base / "data" / "kept.txt") << "kept";
        {
            platform::RebootManager manager;
            manager.Reboot("test");
            manager.Reset("test", base.string());
        }
        REQUIRE(ReadWhole(base / "data" / "kept.txt") == "kept");
        fs::remove_all(base);
    }

    SECTION("hardware watchdog") {
        platform::WatchDog watchdog;
        REQUIRE_FALSE(watchdog.Start());
    }

    SECTION("alarm output pins") {
        linkage::AlarmOutputController controller({linkage::AlarmOutputChannel{1, 17, false}});
        REQUIRE_FALSE(controller.Pulse(1, std::chrono::milliseconds(10)));
        controller.Stop();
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
