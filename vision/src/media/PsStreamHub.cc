#include "media/PsStreamHub.h"

#include <algorithm>

namespace anet::vision::media {

PsStream::PsStream(std::size_t capacity_bytes) : capacity_(capacity_bytes) {}

bool PsStream::Push(const std::uint8_t* data, std::size_t size) {
    bool taken = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ended_) {
            return false;
        }
        if (bytes_.size() + size > capacity_) {
            overflowed_ = true;
            ended_      = true;
        } else {
            bytes_.insert(bytes_.end(), data, data + size);
            last_push_ = Clock::now();
            taken      = true;
        }
    }
    arrived_.notify_all();
    return taken;
}

void PsStream::End() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ended_ = true;
    }
    arrived_.notify_all();
}

bool PsStream::Overflowed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return overflowed_;
}

bool PsStream::Ended() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ended_;
}

std::optional<PsStream::Clock::time_point> PsStream::LastPush() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_push_;
}

int PsStream::Read(std::uint8_t* buffer, int size, std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lock(mutex_);
    // An overflowed stream ends at once: the bytes left would only continue a
    // picture that has already lost its place.
    if (!arrived_.wait_for(lock, wait, [this] { return !bytes_.empty() || ended_; })) {
        return -1;
    }
    if (overflowed_ || bytes_.empty()) {
        return 0;
    }
    const auto count = std::min<std::size_t>(static_cast<std::size_t>(size), bytes_.size());
    std::copy_n(bytes_.begin(), count, buffer);
    bytes_.erase(bytes_.begin(), bytes_.begin() + static_cast<std::ptrdiff_t>(count));
    return static_cast<int>(count);
}

void PsStream::AddReader() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++readers_;
}

void PsStream::RemoveReader() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--readers_ == 0) {
        readerless_since_ = Clock::now();
    }
}

std::optional<PsStream::Clock::time_point> PsStream::ReaderlessSince() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (readers_ > 0) {
        return std::nullopt;
    }
    return readerless_since_;
}

PsStreamHub& PsStreamHub::Instance() {
    static PsStreamHub hub;
    return hub;
}

std::shared_ptr<PsStream> PsStreamHub::Begin(const std::string& id) {
    auto stream = std::make_shared<PsStream>(kCapacityBytes);
    std::shared_ptr<PsStream> previous;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& slot = streams_[id];
        previous   = std::move(slot);
        slot       = stream;
    }
    if (previous) {
        previous->End();
    }
    return stream;
}

void PsStreamHub::Finish(const std::string& id, const std::shared_ptr<PsStream>& stream) {
    if (!stream) {
        return;
    }
    stream->End();
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = streams_.find(id);
    if (found != streams_.end() && found->second == stream) {
        streams_.erase(found);
    }
}

std::shared_ptr<PsStream> PsStreamHub::Current(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = streams_.find(id);
    return found == streams_.end() ? nullptr : found->second;
}

bool PsStreamHub::Receiving(const std::string& id, std::chrono::milliseconds recent) const {
    const auto stream = Current(id);
    if (!stream || stream->Ended()) {
        return false;
    }
    const auto last = stream->LastPush();
    return last && PsStream::Clock::now() - *last <= recent;
}

}  // namespace anet::vision::media
