#pragma once

#include <memory>
#include <string>

#include "media/IDemuxStrategy.h"

struct AVIOContext;

namespace anet::vision::media {

class PsStream;

/// A GB28181 camera (`gb28181://<20-digit id>`): MPEG-PS read from the
/// worker's own receiver through a custom read, with no port, URL or media
/// server in between (specs/0044, GBR-4). The PS stream already carries
/// Annex B video, so no bitstream filter is needed.
class PsDemuxStrategy final : public IDemuxStrategy {
public:
    explicit PsDemuxStrategy(int pullTimeoutSec);
    ~PsDemuxStrategy() override;

    util::ErrorEnum OpenInput(AVFormatContext*& fmt_ctx, const std::string& filename) override;
    bool SupportsRepeat() const override {
        return false;
    }
    bool IsLive() const override {
        return true;
    }
    bool NeedsBsf(VideoCodecType) const override {
        return false;
    }
    bool NeedsFpsControl() const override {
        return false;
    }
    bool ShouldUpdateFpsFromPts() const override {
        return true;
    }

private:
    static int ReadPacket(void* opaque, std::uint8_t* buffer, int size);

    int pull_timeout_sec_;
    std::shared_ptr<PsStream> stream_;
    AVIOContext* io_{nullptr};
    AVFormatContext* fmt_ctx_{nullptr};
};

}  // namespace anet::vision::media
