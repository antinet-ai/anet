#include "catch_amalgamated.hpp"
#include "media/VideoEncoder.h"

#ifdef ANET_VISION_MEDIA_USE_CPU_BACKEND
#include "media/VideoEncoderCpu.h"
#endif

TEST_CASE("Video encoder capability uses a deterministic backend", "[media][encoder][capability]") {
    const auto capability = anet::vision::media::VideoEncoder::Probe(anet::vision::media::VideoCodecType::kH264);

    CHECK_FALSE(capability.backend.empty());
    CHECK_FALSE(capability.detail.empty());

#ifdef ANET_VISION_MEDIA_USE_CPU_BACKEND
    CHECK(capability.backend == "ffmpeg-software");
    CHECK(capability.implementation == "libopenh264");
    CHECK(anet::vision::media::VideoEncoderCpu::IsAllowedEncoderName(anet::vision::media::VideoCodecType::kH264,
                                                              "libopenh264"));
    CHECK_FALSE(anet::vision::media::VideoEncoderCpu::IsAllowedEncoderName(anet::vision::media::VideoCodecType::kH264,
                                                                    "h264_v4l2m2m"));
    CHECK_FALSE(anet::vision::media::VideoEncoderCpu::IsAllowedEncoderName(anet::vision::media::VideoCodecType::kH264,
                                                                    "h264_nvenc"));
#elif defined(ANET_VISION_MEDIA_USE_ROCKCHIP_BACKEND)
    CHECK(capability.available);
    CHECK(capability.backend == "rockchip-mpp-rga");
    CHECK(capability.implementation == "rockchip-mpp");
    const auto h265 = anet::vision::media::VideoEncoder::Probe(anet::vision::media::VideoCodecType::kH265);
    CHECK(h265.implementation != "rockchip-mpp");
    CHECK(h265.detail.find("H264-only") != std::string::npos);
#else
    CHECK(capability.available);
#endif
}
