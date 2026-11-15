#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace anet::vision::network::channel {

inline constexpr std::size_t kFrameHeaderBytes     = 16;
inline constexpr std::size_t kMaxFrameBytes        = 64 * 1024;
inline constexpr std::size_t kMaxFramePayloadBytes = kMaxFrameBytes - kFrameHeaderBytes;

inline constexpr std::size_t kMaxDescriptorsPerRead = 2;

/// A descriptor received with a packet, closed when dropped unless taken.
class OwnedDescriptor {
public:
    OwnedDescriptor() noexcept = default;
    explicit OwnedDescriptor(int fd) noexcept : fd_(fd) {}
    ~OwnedDescriptor();
    OwnedDescriptor(OwnedDescriptor&& other) noexcept : fd_(other.Release()) {}
    OwnedDescriptor& operator=(OwnedDescriptor&& other) noexcept;
    OwnedDescriptor(const OwnedDescriptor&)            = delete;
    OwnedDescriptor& operator=(const OwnedDescriptor&) = delete;

    [[nodiscard]] int Get() const noexcept {
        return fd_;
    }
    int Release() noexcept {
        const int fd = fd_;
        fd_          = -1;
        return fd;
    }

private:
    int fd_{-1};
};

struct PacketLimits {
    std::uint64_t max_bytes{0};
    std::size_t max_parts{0};
};

/// A packet and the descriptors that arrived with its bytes (specs/0032,
/// VMT-9). Every caller decides whether its message may carry any.
struct Packet {
    std::uint64_t request{0};
    std::string message;
    std::vector<std::string> parts;
    std::vector<OwnedDescriptor> descriptors;
};

class FrameError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ReadStatus {
    kPacket,
    kClosed,
};

[[nodiscard]] ReadStatus ReadPacket(int fd, const PacketLimits& limits, Packet& packet);

[[nodiscard]] std::string EncodePacket(const Packet& packet);

void WriteAll(int fd, std::string_view bytes);

/// Writes a packet frame by frame, never holding an encoded copy of it.
void WritePacket(int fd, const Packet& packet);

}  // namespace anet::vision::network::channel
