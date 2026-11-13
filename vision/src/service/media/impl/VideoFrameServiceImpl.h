#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>

#include "service/media/IVideoFrameService.h"

namespace anet::vision::media {
class IVideoFrameProc;
}

namespace anet::vision::service {

class VideoFrameServiceImpl : public IVideoFrameService {
public:
    VideoFrameServiceImpl();
    ~VideoFrameServiceImpl() override;

    VideoFramePtr CopyJpegSrcFrame(VideoFramePtr srcImage) override;

    VideoFramePtr MosaicCopy(VideoFramePtr src, const std::vector<anet::vision::util::Box>& boxes,
                             int strength) override;

    VideoFramePtr DrawLines(VideoFramePtr srcImage,
                            std::vector<std::pair<anet::vision::util::Point, anet::vision::util::Point>> lines,
                            const anet::vision::media::Color& color, int lineWidth = 2) override;

    VideoFramePtr DrawRects(VideoFramePtr srcImage, const std::vector<anet::vision::util::Box>& rects,
                            const anet::vision::media::Color& color, int lineWidth = 2) override;

    VideoFramePtr DrawText(VideoFramePtr srcImage, int x, int y, const std::string& text,
                           const anet::vision::media::Color& color, int fontSize = 50) override;

    bool BeginOSD(VideoFramePtr frame) override;
    void OSDDrawLines(std::vector<std::pair<anet::vision::util::Point, anet::vision::util::Point>> lines,
                      const anet::vision::media::Color& color, int lineWidth) override;
    void OSDDrawLinesFine(std::vector<std::pair<anet::vision::util::Point, anet::vision::util::Point>> lines,
                          const anet::vision::media::Color& color, int lineWidth) override;
    void OSDDrawTextFine(int x, int y, const std::string& text, const anet::vision::media::Color& color,
                         int pixelHeight) override;
    void OSDDrawRoundedRect(const anet::vision::util::Box& rect, const anet::vision::media::Color& color, uint8_t opacity,
                            int radius) override;
    void OSDDrawRoundedRectOutline(const anet::vision::util::Box& rect, const anet::vision::media::Color& color,
                                   uint8_t opacity, int radius) override;
    void OSDDrawFilledRect(const anet::vision::util::Box& rect, const anet::vision::media::Color& color,
                           uint8_t opacity) override;
    void OSDDrawText(int x, int y, const std::string& text, const anet::vision::media::Color& color,
                     int fontSize = 50) override;
    void OSDDrawTextEx(int x, int y, const std::string& text, const anet::vision::media::Color& color, int fontSize,
                       const anet::vision::media::Color& bgColor, uint8_t bgAlpha, bool outline = true,
                       int bgPadding = 4) override;
    void EndOSD() override;

    VideoFramePtr Crop(const VideoFramePtr srcPicture, const anet::vision::util::Box roi) override;

    VideoFramePtr Resize(VideoFramePtr src, int dst_height, int dst_width) override;

    VideoFramePtr Padding(VideoFramePtr src, size_t top, size_t bottom, size_t left, size_t right,
                          anet::vision::media::Color color) override;

    std::vector<u_char> EncodeJpeg(const VideoFramePtr srcPicture, int quality = 95) override;

    VideoFramePtr DecodeJpeg(const std::vector<u_int8_t>& data) override;

    bool EnsureHostData(VideoFramePtr frame) override;

    VideoFramePtr I4202BGR(VideoFramePtr) override;
    VideoFramePtr I4202RGB(VideoFramePtr) override;
    VideoFramePtr BGR2I420(VideoFramePtr) override;
    VideoFramePtr RGB2I420(VideoFramePtr) override;

private:
    std::unique_ptr<anet::vision::media::IVideoFrameProc> proc_;
    std::shared_mutex piv_mtx_;  // Protects standalone DrawText operations.

    // IVideoFrameProc keeps the current BeginOSD frame as mutable session state.
    // Hold this recursive mutex for the complete BeginOSD..EndOSD transaction so
    // concurrent preview streams cannot overwrite or clear another stream's frame.
    std::recursive_mutex osd_session_mtx_;
    bool osd_session_active_{false};
    std::thread::id osd_session_owner_{};
};

}  // namespace anet::vision::service
