// Forward declaration for VideoFramePtr — avoids pulling in media/VideoFrame.h
// (which transitively includes mem/Block.h, mem/FixedBlockPool.h) into service interfaces.

#pragma once

#include <memory>

namespace anet::vision {
namespace media {
    class VideoFrame;
}  // namespace media
}  // namespace anet::vision

namespace anet::vision::media {
using VideoFramePtr = std::shared_ptr<VideoFrame>;
}  // namespace anet::vision::media

// Legacy global alias — kept for backward compatibility.
using VideoFramePtr = std::shared_ptr<anet::vision::media::VideoFrame>;
