#include <string>

#include "catch_amalgamated.hpp"
#include "media/PsStreamHub.h"
#include "service/gb28181/impl/Gb28181SourceServiceImpl.h"

TEST_CASE("GB28181 source resolves a channel identity to the worker's own stream", "[gb28181]") {
    anet::vision::service::Gb28181SourceServiceImpl service;
    anet::vision::service::Gb28181Source source;

    REQUIRE(service.Resolve("34020000001320000001", source));
    CHECK(source.deviceId == "34020000001320000001");
    CHECK(source.logicalUrl == "gb28181://34020000001320000001");
    CHECK(source.mediaUrl == "gb28181://34020000001320000001");

    anet::vision::service::Gb28181Source canonical;
    REQUIRE(service.Resolve(source.logicalUrl, canonical));
    CHECK(canonical.deviceId == source.deviceId);

    CHECK_FALSE(service.Resolve("3402000000132000000", source));
    CHECK_FALSE(service.Resolve("gb28181://3402000000132000000x", source));
    CHECK_FALSE(service.Resolve("rtsp://34020000001320000001", source));
    CHECK_FALSE(service.Resolve("34020000001360000001", source));
    CHECK_FALSE(service.Resolve("gb28181://34020000001370000001", source));
    // Do not turn audio filtering into a strict camera-type allowlist: NVR
    // video channels and vendor-assigned video identifiers must keep working.
    CHECK(service.Resolve("34020000001310000001", source));
}

TEST_CASE("GB28181 source is active only while its stream receives bytes", "[gb28181]") {
    const std::string id = "34020000001320000077";
    auto& hub            = anet::vision::media::PsStreamHub::Instance();
    anet::vision::service::Gb28181SourceServiceImpl service;
    CHECK_FALSE(service.IsStreamActive(id));
    const auto stream = hub.Begin(id);
    CHECK_FALSE(service.IsStreamActive("gb28181://" + id));
    const std::uint8_t pack[] = {0, 0, 1, 0xba};
    REQUIRE(stream->Push(pack, sizeof(pack)));
    CHECK(service.IsStreamActive("gb28181://" + id));
    hub.Finish(id, stream);
    CHECK_FALSE(service.IsStreamActive(id));
}
