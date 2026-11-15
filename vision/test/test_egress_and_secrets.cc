#include <chrono>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "catch_amalgamated.hpp"
#include "service/camera/impl/CameraServiceImpl.h"
#include "service/onvif/impl/OnvifProtocol.h"
#include "service/system/dto/SystemConfigTypes.h"
#include "support/ScopedEgress.h"
#include "util/Egress.h"
#include "util/SecretBox.h"

using namespace anet::vision;
namespace egress  = util::egress;
namespace secrets = util::secrets;

using test::ScopedEgress;

TEST_CASE("Outbound kinds pass the gate only when the site switched them on", "[egress]") {
    ScopedEgress scope({egress::Kind::kWebhook});
    REQUIRE_FALSE(egress::Permit(egress::Kind::kMqtt, "broker"));
    REQUIRE_FALSE(egress::Permit(egress::Kind::kImageDownload, "example.com"));
    REQUIRE(egress::Permit(egress::Kind::kWebhook, "hooks.site"));
    REQUIRE(egress::Permit(egress::Kind::kCamera, "192.0.2.10"));
    REQUIRE(scope.reports.size() == 2);
    REQUIRE(egress::Refusal(egress::Kind::kMqtt).find("mqtt") != std::string::npos);
    REQUIRE(egress::FromName("telnet") == std::nullopt);
    REQUIRE(egress::FromName("remote_model") == egress::Kind::kRemoteModel);
    REQUIRE(egress::HostOf("rtsp://user:pa:ss@192.0.2.10:554/stream?x=1") == "192.0.2.10");
    REQUIRE(egress::HostOf("https://[2001:db8::1]:8443/hook") == "[2001:db8::1]");
    REQUIRE(egress::HostOf("10.0.0.5") == "10.0.0.5");
}

TEST_CASE("Uses are reported at the first use and then counted per interval", "[egress]") {
    ScopedEgress scope({});
    for (int use = 0; use < 5; ++use) {
        REQUIRE(egress::Permit(egress::Kind::kCamera, "cam-1"));
    }
    REQUIRE(scope.reports ==
            std::vector<std::tuple<std::string, std::string, std::uint64_t>>{{"camera", "cam-1", 1}});
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    egress::FlushDue();
    REQUIRE(scope.reports.size() == 2);
    REQUIRE(scope.reports.back() ==
            std::make_tuple(std::string("camera"), std::string("cam-1"), std::uint64_t{4}));
    egress::FlushDue();
    REQUIRE(scope.reports.size() == 2);
}

TEST_CASE("ONVIF discovery needs its kind and a named interface", "[egress]") {
    {
        ScopedEgress scope({egress::Kind::kOnvifDiscovery});
        REQUIRE_THROWS_WITH(service::onvif::Discover("", 10),
                            Catch::Matchers::ContainsSubstring("onvif_discovery"));
    }
    {
        ScopedEgress scope({}, "lo");
        REQUIRE_THROWS_WITH(service::onvif::Discover("", 10),
                            Catch::Matchers::ContainsSubstring("onvif_discovery"));
    }
    // Switched on, the probe goes only to the named interface; one that does
    // not exist leaves no interface to probe.
    ScopedEgress scope({egress::Kind::kOnvifDiscovery}, "anet-none0");
    REQUIRE_THROWS_WITH(service::onvif::Discover("", 10), "no_interface");
}

TEST_CASE("Credentials are sealed at rest and refused when stored plain", "[secrets]") {
    const auto sealed = secrets::Seal("hunter2");
    REQUIRE(secrets::IsSealed(sealed));
    REQUIRE(sealed.find("hunter2") == std::string::npos);
    REQUIRE(secrets::Seal("hunter2") != sealed);
    REQUIRE(secrets::Open(sealed) == "hunter2");
    REQUIRE(secrets::Open(secrets::Seal("")).empty());
    REQUIRE_THROWS(secrets::Open("hunter2"));
    auto tampered                 = sealed;
    tampered[tampered.size() - 3] = tampered[tampered.size() - 3] == 'A' ? 'B' : 'A';
    REQUIRE_THROWS(secrets::Open(tampered));
    REQUIRE(secrets::OpenOrEmpty("").empty());
    REQUIRE_THROWS(secrets::OpenOrEmpty("plain"));

    service::CameraEntity camera;
    camera.url = "rtsp://admin:hunter2@192.0.2.10/stream";
    nlohmann::json stored;
    to_json(stored, camera);
    REQUIRE(stored.dump().find("hunter2") == std::string::npos);
    service::CameraEntity loaded;
    from_json(stored, loaded);
    REQUIRE(loaded.url == camera.url);
    stored["url"] = camera.url;
    REQUIRE_THROWS(from_json(stored, loaded));

    MqttUnitParam mqtt;
    mqtt.passwd                = "broker-secret";
    nlohmann::json mqtt_stored = mqtt;
    REQUIRE(mqtt_stored.dump().find("broker-secret") == std::string::npos);
    REQUIRE(mqtt_stored.get<MqttUnitParam>().passwd == "broker-secret");
    mqtt_stored["passwd"] = "broker-secret";
    REQUIRE_THROWS(mqtt_stored.get<MqttUnitParam>());
}

TEST_CASE("Reads redact stream passwords and API keys", "[secrets]") {
    REQUIRE(secrets::RedactUrlPassword("rtsp://admin:hunter2@192.0.2.10:554/s?a=b@c") ==
            "rtsp://admin:***@192.0.2.10:554/s?a=b@c");
    REQUIRE(secrets::RedactUrlPassword("rtsp://192.0.2.10/s") == "rtsp://192.0.2.10/s");
    REQUIRE(secrets::RedactUrlPassword("rtsp://admin@192.0.2.10/s") == "rtsp://admin@192.0.2.10/s");
    REQUIRE(secrets::IsSecretParamKey("api_key"));
    REQUIRE(secrets::IsSecretParamKey("openai.api_key"));
    REQUIRE_FALSE(secrets::IsSecretParamKey("openai.base_url"));
    REQUIRE_FALSE(secrets::IsSecretParamKey("not_api_key"));
}
