#include "media/PsDemuxStrategy.h"

#include <chrono>
#include <thread>

#include "media/PsStreamHub.h"
#include "util/Log.h"

extern "C" {
#include "libavformat/avformat.h"
#include "libavutil/mem.h"
}

namespace anet::vision::media {

namespace {
    constexpr const char* kTag              = "[DEMUX] ";
    constexpr const char* kScheme           = "gb28181://";
    constexpr int kReadBufferBytes          = 64 * 1024;
    constexpr auto kWaitSlice               = std::chrono::milliseconds(100);
    constexpr int kDefaultPullTimeoutSecond = 5;

    bool Interrupted(const AVFormatContext* fmt_ctx) {
        return fmt_ctx && fmt_ctx->interrupt_callback.callback &&
               fmt_ctx->interrupt_callback.callback(fmt_ctx->interrupt_callback.opaque) != 0;
    }
}  // namespace

PsDemuxStrategy::PsDemuxStrategy(int pullTimeoutSec)
    : pull_timeout_sec_(pullTimeoutSec >= 1 && pullTimeoutSec <= 300 ? pullTimeoutSec
                                                                     : kDefaultPullTimeoutSecond) {}

PsDemuxStrategy::~PsDemuxStrategy() {
    // The demuxer closes its format context before it releases the strategy;
    // a custom read context is never freed by avformat_close_input.
    if (io_) {
        av_freep(&io_->buffer);
        avio_context_free(&io_);
    }
    if (stream_) {
        stream_->RemoveReader();
    }
}

int PsDemuxStrategy::ReadPacket(void* opaque, std::uint8_t* buffer, int size) {
    auto* self     = static_cast<PsDemuxStrategy*>(opaque);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(self->pull_timeout_sec_);
    while (true) {
        if (Interrupted(self->fmt_ctx_)) {
            return AVERROR_EXIT;
        }
        const int count = self->stream_->Read(buffer, size, kWaitSlice);
        if (count > 0) {
            return count;
        }
        if (count == 0) {
            return AVERROR_EOF;
        }
        if (std::chrono::steady_clock::now() >= end) {
            // A camera that stops sending is a stalled source, as a silent
            // network camera is: the demuxer fails and opens the stream again.
            return AVERROR(ETIMEDOUT);
        }
    }
}

util::ErrorEnum PsDemuxStrategy::OpenInput(AVFormatContext*& fmt_ctx, const std::string& filename) {
    fmt_ctx_ = fmt_ctx;
    if (filename.rfind(kScheme, 0) != 0) {
        return util::ErrorEnum::DemuxOpenInvalidUrl;
    }
    const auto id  = filename.substr(std::char_traits<char>::length(kScheme));
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(pull_timeout_sec_);
    while (!(stream_ = PsStreamHub::Instance().Current(id))) {
        if (Interrupted(fmt_ctx) || std::chrono::steady_clock::now() >= end) {
            LOG_INFO("{}No GB28181 media for {} within {} s", kTag, id, pull_timeout_sec_);
            return util::ErrorEnum::DemuxOpenStreamFail;
        }
        std::this_thread::sleep_for(kWaitSlice);
    }
    stream_->AddReader();

    auto* buffer = static_cast<unsigned char*>(av_malloc(kReadBufferBytes));
    if (!buffer) {
        return util::ErrorEnum::DemuxOpenStreamFail;
    }
    io_ =
        avio_alloc_context(buffer, kReadBufferBytes, 0, this, &PsDemuxStrategy::ReadPacket, nullptr, nullptr);
    if (!io_) {
        av_free(buffer);
        return util::ErrorEnum::DemuxOpenStreamFail;
    }
    io_->seekable = 0;
    fmt_ctx->pb   = io_;
    fmt_ctx->flags |= AVFMT_FLAG_CUSTOM_IO;

    AVDictionary* options = nullptr;
    av_dict_set(&options, "analyzeduration", "1000000", 0);
    av_dict_set(&options, "probesize", "1048576", 0);
    av_dict_set(&options, "fpsprobesize", "5", 0);
    const AVInputFormat* format = av_find_input_format("mpeg");
    const int ret = avformat_open_input(&fmt_ctx, nullptr, const_cast<AVInputFormat*>(format), &options);
    av_dict_free(&options);
    if (ret != 0 || !fmt_ctx) {
        // avformat_open_input frees the context on failure; the read context
        // stays ours and is released with the strategy.
        fmt_ctx  = nullptr;
        fmt_ctx_ = nullptr;
        LOG_WARN("{}Open GB28181 media for {} failed. ret:{}", kTag, id, ret);
        return util::ErrorEnum::DemuxOpenStreamFail;
    }
    fmt_ctx_ = fmt_ctx;
    LOG_INFO("{}Open GB28181 media for {}.", kTag, id);
    return util::ErrorEnum::Success;
}

}  // namespace anet::vision::media
