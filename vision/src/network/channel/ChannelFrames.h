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

struct PacketLimits {
    std::uint64_t max_bytes{0};
    std::size_t max_parts{0};
};

struct Packet {
    std::uint64_t request{0};
    std::string message;
    std::vector<std::string> parts;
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

}  // namespace anet::vision::network::channel
