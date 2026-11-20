#include "catch_amalgamated.hpp"
#include "nlohmann/json.hpp"
#include "util/PathUtil.h"
/*
 * test_network_config_service_impl.cc — NetworkConfigServiceImpl unit tests
 *
 * Strategy: Test construction, DNS defaults, and network card query.
 * Full hardware-dependent tests (SetCardInfo, ApplyCardInfoAsync) are tagged [.device].
 */
#include <chrono>
#include <filesystem>
#include <optional>

#include "mock/MockDeviceInfoService.h"
#include "service/network/impl/NetworkConfigServiceImpl.h"
#include "support/MockDefaults.h"
#include "support/ScopedPathOverride.h"
#include "support/ScopedServiceOverride.h"
#include "util/HostChanges.h"

using namespace anet::vision::service;

namespace {

struct NetworkConfigDependencies {
    anet::vision::test::MockDeviceInfoService deviceInfoSvc;
    anet::vision::test::NamedExpectations expectations;
    anet::vision::test::ScopedServiceOverride<IDeviceHardware> deviceInfo{deviceInfoSvc};

    NetworkConfigDependencies() {
        expectations.push_back(
            NAMED_ALLOW_CALL(deviceInfoSvc, GetMacs())
                .RETURN((std::vector<std::pair<std::string, std::string>>{{"eth0", "00:11:22:33:44:55"}})));
    }
};

}  // namespace

TEST_CASE("NetworkConfigServiceImpl: GetCfgDns returns default DNS", "[network-config]") {
    std::string testDir = "/tmp/anet_vision_netcfg_test_" +
                          std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(testDir);

    anet::vision::test::ScopedPathOverride path_override(testDir, testDir);
    NetworkConfigDependencies mocks;

    NetworkConfigServiceImpl sut;
    auto dns = sut.GetCfgDns();
    // Default DNS should contain at least one entry
    REQUIRE(!dns.empty());

    std::filesystem::remove_all(testDir);
}

TEST_CASE("NetworkConfigServiceImpl: SetDnss and verify", "[network-config]") {
    std::string testDir = "/tmp/anet_vision_netcfg_test_" +
                          std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(testDir);

    anet::vision::test::ScopedPathOverride path_override(testDir, testDir);
    NetworkConfigDependencies mocks;

    NetworkConfigServiceImpl sut;

    // DNS is a host change made by the host helper through the service
    // (specs/0039); here the service answers that it was done.
    std::vector<nlohmann::json> asked;
    anet::vision::util::host::Install([&](const nlohmann::json& change, std::optional<std::uint64_t>) {
        asked.push_back(change);
        return anet::vision::util::host::Outcome{true, ""};
    });
    struct Uninstall {
        ~Uninstall() {
            anet::vision::util::host::Install(nullptr);
        }
    } uninstall;

    std::vector<std::string> newDns = {"8.8.8.8", "8.8.4.4"};
    auto result                     = sut.SetDnss(newDns);
    REQUIRE(result == true);
    REQUIRE(!asked.empty());
    CHECK(asked.back()["change"] == "dns");
    CHECK(asked.back()["servers"] == nlohmann::json(newDns));

    auto dns = sut.GetCfgDns();
    REQUIRE(dns.size() >= 2);

    std::filesystem::remove_all(testDir);
}
