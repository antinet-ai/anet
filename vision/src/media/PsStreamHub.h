#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace anet::vision::media {

/// The MPEG-PS bytes of one invited GB28181 stream, in order, from the RTP
/// receiver to the demuxer that reads it (specs/0044, GBR-3 to GBR-5).
/// Bytes are never dropped inside a stream: a stream whose reader falls
/// behind by more than its capacity is marked overflowed and ends.
class PsStream {
public:
    using Clock = std::chrono::steady_clock;

    explicit PsStream(std::size_t capacity_bytes);

    /// Appends bytes; returns false, and ends the stream, when they would
    /// leave more than the capacity unread.
    bool Push(const std::uint8_t* data, std::size_t size);
    void End();

    [[nodiscard]] bool Overflowed() const;
    [[nodiscard]] bool Ended() const;
    [[nodiscard]] std::optional<Clock::time_point> LastPush() const;

    /// Copies up to `size` bytes. Returns the count, 0 once the stream has
    /// ended and nothing is left, or -1 when nothing arrived within `wait`.
    int Read(std::uint8_t* buffer, int size, std::chrono::milliseconds wait);

    void AddReader();
    void RemoveReader();
    /// When the stream last had no reader, or nothing while one reads.
    [[nodiscard]] std::optional<Clock::time_point> ReaderlessSince() const;

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable arrived_;
    std::deque<std::uint8_t> bytes_;
    bool ended_{false};
    bool overflowed_{false};
    std::optional<Clock::time_point> last_push_;
    int readers_{0};
    Clock::time_point readerless_since_{Clock::now()};
};

/// The current stream of each GB28181 channel, by its 20-digit id.
class PsStreamHub {
public:
    static constexpr std::size_t kCapacityBytes = 4 * 1024 * 1024;

    static PsStreamHub& Instance();

    /// Starts a new stream for `id`, ending the one before it.
    std::shared_ptr<PsStream> Begin(const std::string& id);
    /// Ends `stream` and forgets it if it is still the current one for `id`.
    void Finish(const std::string& id, const std::shared_ptr<PsStream>& stream);
    /// The current stream of `id`, or null.
    std::shared_ptr<PsStream> Current(const std::string& id) const;
    /// Whether `id` has a stream that received bytes within `recent`.
    bool Receiving(const std::string& id, std::chrono::milliseconds recent) const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, std::shared_ptr<PsStream>> streams_;
};

}  // namespace anet::vision::media
