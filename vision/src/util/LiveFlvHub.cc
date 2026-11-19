#include "util/LiveFlvHub.h"

#include <algorithm>
#include <utility>

namespace anet::vision {

LiveFlvReader::LiveFlvReader(std::size_t max_pending_bytes, std::function<void()> on_change)
    : max_pending_bytes_(max_pending_bytes), on_change_(std::move(on_change)) {}

std::string LiveFlvReader::Take(std::size_t max_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto count  = std::min(max_bytes, pending_.size());
    std::string piece = pending_.substr(0, count);
    pending_.erase(0, count);
    return piece;
}

bool LiveFlvReader::HasPending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !pending_.empty();
}

LiveEnd LiveFlvReader::Ended() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ended_;
}

void LiveFlvReader::End(LiveEnd reason) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ended_ != LiveEnd::kNone) {
            return;
        }
        ended_ = reason;
        pending_.clear();
    }
    on_change_();
}

void LiveFlvReader::Append(const std::uint8_t* data, std::size_t size) {
    bool behind = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ended_ != LiveEnd::kNone) {
            return;
        }
        if (pending_.size() + size > max_pending_bytes_) {
            behind = true;
        } else {
            pending_.append(reinterpret_cast<const char*>(data), size);
        }
    }
    if (behind) {
        End(LiveEnd::kBehind);
        return;
    }
    on_change_();
}

void LiveFlvHub::Write(const std::uint8_t* data, std::size_t size) {
    std::vector<std::shared_ptr<LiveFlvReader>> receiving;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!header_done_) {
            header_.append(reinterpret_cast<const char*>(data), size);
            return;
        }
        for (const auto& reader : readers_) {
            if (reader->started_) {
                receiving.push_back(reader);
            }
        }
    }
    for (const auto& reader : receiving) {
        reader->Append(data, size);
    }
}

void LiveFlvHub::HeaderWritten() {
    std::vector<std::shared_ptr<LiveFlvReader>> waiting;
    std::string header;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        header_done_ = true;
        header       = header_;
        waiting      = readers_;
    }
    for (const auto& reader : waiting) {
        reader->Append(reinterpret_cast<const std::uint8_t*>(header.data()), header.size());
    }
}

void LiveFlvHub::BeginPacket(bool keyframe) {
    if (!keyframe) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& reader : readers_) {
        reader->started_ = true;
    }
}

void LiveFlvHub::Subscribe(const std::shared_ptr<LiveFlvReader>& reader) {
    std::string header;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        readers_.push_back(reader);
        if (!header_done_) {
            return;
        }
        header = header_;
    }
    reader->Append(reinterpret_cast<const std::uint8_t*>(header.data()), header.size());
}

void LiveFlvHub::Unsubscribe(const std::shared_ptr<LiveFlvReader>& reader) {
    std::lock_guard<std::mutex> lock(mutex_);
    readers_.erase(std::remove(readers_.begin(), readers_.end(), reader), readers_.end());
}

std::size_t LiveFlvHub::ReaderCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return readers_.size();
}

void LiveFlvHub::EndAll(LiveEnd reason) {
    std::vector<std::shared_ptr<LiveFlvReader>> ending;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ending.swap(readers_);
        header_.clear();
        header_done_ = false;
    }
    for (const auto& reader : ending) {
        reader->End(reason);
    }
}

}  // namespace anet::vision
