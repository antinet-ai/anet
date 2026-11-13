#include "catch_amalgamated.hpp"
#include "media/NetworkDemuxStrategy.h"

TEST_CASE("NetworkDemuxStrategy models RTMP as a packetized live source", "[media][rtmp]") {
    anet::vision::media::NetworkDemuxStrategy strategy;

    CHECK(strategy.IsLive());
    CHECK_FALSE(strategy.SupportsRepeat());
    CHECK_FALSE(strategy.NeedsFpsControl());
    CHECK(strategy.ShouldUpdateFpsFromPts());
    CHECK(strategy.NeedsBsf(anet::vision::media::VideoCodecType::kH264));
    CHECK(strategy.NeedsBsf(anet::vision::media::VideoCodecType::kH265));
    CHECK_FALSE(strategy.NeedsBsf(anet::vision::media::VideoCodecType::kMjpeg));
}
