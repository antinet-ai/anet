#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace anet::vision {

/// Why a live reader stopped receiving (specs/0043): it fell behind its
/// bound, the publisher stopped or restarted, or its reader left.
enum class LiveEnd {
    kNone,
    kBehind,
    kStopped,
    kCancelled,
};

/// One reader of a live FLV stream: the publisher appends whole tags, the
/// service channel takes pieces of at most its piece size. Bounded; a reader
/// that holds more than its bound is ended, never given a stream with bytes
/// missing (LIV-4).
class LiveFlvReader {
public:
    LiveFlvReader(std::size_t max_pending_bytes, std::function<void()> on_change);

    LiveFlvReader(const LiveFlvReader&)            = delete;
    LiveFlvReader& operator=(const LiveFlvReader&) = delete;

    /// Up to `max_bytes` of what waits, removed from the reader; empty when
    /// nothing waits.
    std::string Take(std::size_t max_bytes);

    [[nodiscard]] bool HasPending() const;

    /// Why it ended, or `kNone` while it reads.
    [[nodiscard]] LiveEnd Ended() const;

    void End(LiveEnd reason);

private:
    friend class LiveFlvHub;

    void Append(const std::uint8_t* data, std::size_t size);

    const std::size_t max_pending_bytes_;
    const std::function<void()> on_change_;
    mutable std::mutex mutex_;
    std::string pending_;
    LiveEnd ended_{LiveEnd::kNone};
    /// Set by the hub: the reader takes tags from the next keyframe on.
    bool started_{false};
};

/// The bytes one FLV publisher writes, handed to every reader of its live
/// view (LIV-3): each reader gets the stream's header (file header, metadata
/// and sequence header) and then whole tags from a keyframe on.
class LiveFlvHub {
public:
    /// What the muxer writes, in the order it writes it.
    void Write(const std::uint8_t* data, std::size_t size);

    /// Called after the header is written and flushed, and before each
    /// packet is written, so tags reach readers whole and from a keyframe.
    void HeaderWritten();
    void BeginPacket(bool keyframe);

    void Subscribe(const std::shared_ptr<LiveFlvReader>& reader);
    void Unsubscribe(const std::shared_ptr<LiveFlvReader>& reader);
    [[nodiscard]] std::size_t ReaderCount() const;

    /// The publisher stopped or will write a new header: every reader ends,
    /// since a stream cannot hold two headers.
    void EndAll(LiveEnd reason);

private:
    mutable std::mutex mutex_;
    std::string header_;
    bool header_done_{false};
    std::vector<std::shared_ptr<LiveFlvReader>> readers_;
};

}  // namespace anet::vision
