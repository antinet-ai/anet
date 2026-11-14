#include "network/channel/ChannelFrames.h"

#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iterator>

namespace anet::vision::network::channel {
namespace {

    enum class FrameKind : std::uint8_t {
        kContinues  = 0,
        kEndsPart   = 1,
        kEndsPacket = 2,
    };

    enum class Fill {
        kFilled,
        kEndBeforeAnyByte,
    };

    Fill ReadExactOrEnd(int fd, char* buffer, std::size_t size) {
        std::size_t filled = 0;
        while (filled < size) {
            const auto count = read(fd, buffer + filled, size - filled);
            if (count == 0) {
                if (filled == 0) {
                    return Fill::kEndBeforeAnyByte;
                }
                throw FrameError("the channel ended inside a frame");
            }
            if (count < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw FrameError(std::string("the channel could not be read: ") + std::strerror(errno));
            }
            filled += static_cast<std::size_t>(count);
        }
        return Fill::kFilled;
    }

    std::uint64_t LittleEndian64(const unsigned char* bytes) {
        std::uint64_t value = 0;
        for (int index = 7; index >= 0; --index) {
            value = (value << 8) | bytes[index];
        }
        return value;
    }

    std::uint32_t LittleEndian32(const unsigned char* bytes) {
        std::uint32_t value = 0;
        for (int index = 3; index >= 0; --index) {
            value = (value << 8) | bytes[index];
        }
        return value;
    }

    void AppendFrame(std::string& encoded, std::uint64_t request, FrameKind kind, std::string_view payload) {
        unsigned char header[kFrameHeaderBytes]{};
        for (int index = 0; index < 8; ++index) {
            header[index] = static_cast<unsigned char>(request >> (8 * index));
        }
        header[8]         = static_cast<unsigned char>(kind);
        const auto length = static_cast<std::uint32_t>(payload.size());
        for (int index = 0; index < 4; ++index) {
            header[12 + index] = static_cast<unsigned char>(length >> (8 * index));
        }
        encoded.append(reinterpret_cast<const char*>(header), kFrameHeaderBytes);
        encoded.append(payload);
    }

}  // namespace

ReadStatus ReadPacket(int fd, const PacketLimits& limits, Packet& packet) {
    packet                    = Packet{};
    bool started              = false;
    std::uint64_t total_bytes = 0;
    std::vector<std::string> parts;
    std::string current;
    while (true) {
        unsigned char header[kFrameHeaderBytes];
        if (ReadExactOrEnd(fd, reinterpret_cast<char*>(header), kFrameHeaderBytes) ==
            Fill::kEndBeforeAnyByte) {
            if (!started) {
                return ReadStatus::kClosed;
            }
            throw FrameError("the channel ended inside a packet");
        }
        const auto request = LittleEndian64(header);
        const auto kind    = header[8];
        if (kind > static_cast<std::uint8_t>(FrameKind::kEndsPacket)) {
            throw FrameError("a frame has an unknown kind");
        }
        if (header[9] != 0 || header[10] != 0 || header[11] != 0) {
            throw FrameError("a frame's reserved bytes are not zero");
        }
        const auto length = LittleEndian32(header + 12);
        if (length > kMaxFramePayloadBytes) {
            throw FrameError("a frame is larger than the frame limit");
        }
        if (length == 0 && kind == static_cast<std::uint8_t>(FrameKind::kContinues)) {
            throw FrameError("a frame that continues its part carries no payload");
        }
        if (!started) {
            packet.request = request;
            started        = true;
        } else if (packet.request != request) {
            throw FrameError("a packet was interrupted by a frame of another request");
        }
        total_bytes += length;
        if (total_bytes > limits.max_bytes) {
            throw FrameError("a packet is larger than the packet limit");
        }
        const auto start = current.size();
        current.resize(start + length);
        if (length > 0 && ReadExactOrEnd(fd, current.data() + start, length) == Fill::kEndBeforeAnyByte) {
            throw FrameError("the channel ended inside a frame");
        }
        if (kind == static_cast<std::uint8_t>(FrameKind::kContinues)) {
            continue;
        }
        if (parts.size() >= limits.max_parts) {
            throw FrameError("a packet has more parts than the packet limit");
        }
        parts.push_back(std::move(current));
        current.clear();
        if (kind == static_cast<std::uint8_t>(FrameKind::kEndsPacket)) {
            packet.message = std::move(parts.front());
            packet.parts.assign(std::make_move_iterator(parts.begin() + 1),
                                std::make_move_iterator(parts.end()));
            return ReadStatus::kPacket;
        }
    }
}

std::string EncodePacket(const Packet& packet) {
    std::string encoded;
    std::vector<std::string_view> parts;
    parts.reserve(1 + packet.parts.size());
    parts.emplace_back(packet.message);
    for (const auto& part : packet.parts) {
        parts.emplace_back(part);
    }
    for (std::size_t index = 0; index < parts.size(); ++index) {
        const auto ending = index + 1 == parts.size() ? FrameKind::kEndsPacket : FrameKind::kEndsPart;
        auto remaining    = parts[index];
        if (remaining.empty()) {
            AppendFrame(encoded, packet.request, ending, {});
            continue;
        }
        while (!remaining.empty()) {
            const auto chunk = remaining.substr(0, kMaxFramePayloadBytes);
            remaining.remove_prefix(chunk.size());
            AppendFrame(encoded, packet.request, remaining.empty() ? ending : FrameKind::kContinues, chunk);
        }
    }
    return encoded;
}

void WriteAll(int fd, std::string_view bytes) {
    while (!bytes.empty()) {
        const auto written = write(fd, bytes.data(), bytes.size());
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw FrameError(std::string("the channel could not be written: ") + std::strerror(errno));
        }
        bytes.remove_prefix(static_cast<std::size_t>(written));
    }
}

}  // namespace anet::vision::network::channel
