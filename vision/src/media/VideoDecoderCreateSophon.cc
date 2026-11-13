// VideoDecoderCreateSophon.cc — Sophon backend factory for VideoDecoder.
// Compiled only when ANET_VISION_MEDIA_USE_SOPHON_BACKEND is ON (CMake file-level switching).

#include "media/VideoDecoder.h"
#include "media/VideoDecoderSophon.h"

namespace anet::vision {
namespace media {

    std::unique_ptr<VideoDecoder> VideoDecoder::Create(size_t name, void* mediaHandle) {
        return std::make_unique<VideoDecoderSophon>(name, mediaHandle);
    }

    VideoDecoderCapability VideoDecoder::Probe(VideoCodecType type) {
        return VideoDecoderSophon::Probe(type);
    }

}  // namespace media
}  // namespace anet::vision
