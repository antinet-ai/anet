#include <cerrno>
#include <nlohmann/json.hpp>
#include <vector>

#include "catch_amalgamated.hpp"
#include "mock/MockNetworkConfig.h"
#include "service/network/DeviceDiscoveryTypes.h"
#include "service/network/impl/DeviceDiscoveryReceivePolicy.h"
#include "service/network/impl/DeviceDiscoveryServiceImpl.h"
#include "support/ScopedServiceOverride.h"

TEST_CASE("DeviceDiscoveryService: response envelopes survive JSON round trip", "[device-discovery]") {
    SECTION("probe response") {
        anet::vision::service::DiscoveryProbeSend response;
        response.cmd     = "probe";
        response.type    = "ack";
        response.reqId   = "probe-request";
        response.resCode = 0;
        response.resMsg  = "Success";

        nlohmann::json encoded = response;
        auto decoded           = encoded.get<anet::vision::service::DiscoveryProbeSend>();

        REQUIRE(encoded.at("cmd") == "probe");
        REQUIRE(encoded.at("type") == "ack");
        REQUIRE(encoded.at("reqId") == "probe-request");
        REQUIRE(decoded.cmd == response.cmd);
        REQUIRE(decoded.type == response.type);
        REQUIRE(decoded.reqId == response.reqId);
    }
}

TEST_CASE("DeviceDiscoveryService: classify receive errors", "[device-discovery]") {
    using anet::vision::service::detail::ClassifyMulticastReceiveError;
    using anet::vision::service::detail::MulticastReceiveAction;

    REQUIRE(ClassifyMulticastReceiveError(EAGAIN) == MulticastReceiveAction::kRetry);
    REQUIRE(ClassifyMulticastReceiveError(EWOULDBLOCK) == MulticastReceiveAction::kRetry);
    REQUIRE(ClassifyMulticastReceiveError(EINTR) == MulticastReceiveAction::kRetry);
    REQUIRE(ClassifyMulticastReceiveError(EBADF) == MulticastReceiveAction::kRestartSocket);
    REQUIRE(ClassifyMulticastReceiveError(ENETDOWN) == MulticastReceiveAction::kRestartSocket);
}

TEST_CASE("DeviceDiscoveryService: only a probe is answered, at a bounded rate", "[device-discovery]") {
    using anet::vision::service::detail::IsProductionDiscoveryCommandAllowed;
    using anet::vision::service::detail::ProbeRateLimit;

    REQUIRE(IsProductionDiscoveryCommandAllowed("probe"));
    for (const auto* command : {"modifyNetCard", "writeHWInfo", "modifyAuthCode", "queryAuthMessage", ""})
        REQUIRE_FALSE(IsProductionDiscoveryCommandAllowed(command));

    ProbeRateLimit limit;
    const auto start = ProbeRateLimit::Clock::now();
    CHECK(limit.Admit("192.0.2.1", start));
    CHECK_FALSE(limit.Admit("192.0.2.1", start + std::chrono::milliseconds(999)));
    CHECK(limit.Admit("192.0.2.1", start + std::chrono::milliseconds(1000)));
    const auto later = start + std::chrono::seconds(5);
    for (std::size_t sender = 0; sender < ProbeRateLimit::kAnswersPerSecond; ++sender)
        CHECK(limit.Admit("198.51.100." + std::to_string(sender), later));
    CHECK_FALSE(limit.Admit("203.0.113.1", later + std::chrono::milliseconds(10)));
    CHECK(limit.Admit("203.0.113.1", later + std::chrono::seconds(1)));
}

TEST_CASE("DeviceDiscoveryService: the probe answer names only the interface, model and version",
          "[device-discovery]") {
    const auto answer =
        anet::vision::service::detail::ProbeAnswer("request-7", "eth0", "192.0.2.10", "Box 9", "1.2.3");
    CHECK(answer.at("reqId") == "request-7");
    CHECK(answer.at("type") == "ack");
    const auto& cards = answer.at("resData").at("netCardList");
    REQUIRE(cards.size() == 1);
    CHECK(cards[0] == nlohmann::json{{"ethName", "eth0"}, {"ipAddr", "192.0.2.10"}});
    const auto text = answer.dump();
    for (const auto* absent : {"deviceSn", "netMask", "gateway", "dhcp", "mainCard"})
        CHECK(text.find(absent) == std::string::npos);
    CHECK(answer.at("resData").at("devInfoList").size() == 2);
}

TEST_CASE("DeviceDiscoveryService: lifecycle safety", "[device-discovery]") {
    SECTION("Stop before Start is safe") {
        anet::vision::service::DeviceDiscoveryServiceImpl sut("eth0", "239.255.0.0", 46000);
        sut.Stop();  // Must not crash
    }

    SECTION("Double Stop is safe") {
        anet::vision::service::DeviceDiscoveryServiceImpl sut("eth0", "239.255.0.0", 46000);
        sut.Stop();
        sut.Stop();  // Must not crash
    }
}

TEST_CASE("DeviceDiscoveryService: Start then Stop", "[device-discovery]") {
    anet::vision::test::MockNetworkConfig networkSvc;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::INetworkConfig> registration(networkSvc);
    // Some test hosts cannot join multicast through INADDR_ANY. The service
    // then asks the network service for a main-interface fallback; keep that
    // environment-dependent branch inside the mock contract.
    ALLOW_CALL(networkSvc, GetCardRealInfos()).RETURN(std::vector<anet::vision::platform::NetCardInfo>{});

    anet::vision::service::DeviceDiscoveryServiceImpl sut("eth0", "239.255.0.0", 46000);
    REQUIRE_NOTHROW(sut.Start());
    REQUIRE_NOTHROW(sut.Stop());
}
