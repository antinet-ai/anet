#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "media/PsDemuxStrategy.h"
#include "media/PsStreamHub.h"

extern "C" {
#include "libavformat/avformat.h"
}

using namespace std::chrono_literals;

namespace {
using Bytes = std::vector<std::uint8_t>;

void Append(Bytes& out, std::initializer_list<std::uint8_t> bytes) {
    out.insert(out.end(), bytes);
}

// One MPEG-PS pack as GB28181 cameras send it: pack header, program stream
// map naming H.264 (stream type 0x1B) on stream 0xE0, and a PES with the
// access unit and its presentation time.
Bytes Pack(const Bytes& accessUnit, std::uint64_t pts) {
    Bytes out;
    Append(out, {0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8});
    Append(out, {0x00, 0x00, 0x01, 0xBC, 0x00, 0x0E, 0xE0, 0xFF, 0x00, 0x00,
                 0x00, 0x04, 0x1B, 0xE0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
    const std::size_t pesLength = 3 + 5 + accessUnit.size();
    Append(out, {0x00, 0x00, 0x01, 0xE0, static_cast<std::uint8_t>(pesLength >> 8),
                 static_cast<std::uint8_t>(pesLength & 0xFF), 0x80, 0x80, 0x05,
                 static_cast<std::uint8_t>(0x21 | ((pts >> 29) & 0x0E)), static_cast<std::uint8_t>(pts >> 22),
                 static_cast<std::uint8_t>(((pts >> 14) & 0xFE) | 1), static_cast<std::uint8_t>(pts >> 7),
                 static_cast<std::uint8_t>(((pts << 1) & 0xFE) | 1)});
    out.insert(out.end(), accessUnit.begin(), accessUnit.end());
    return out;
}

Bytes Keyframe() {
    return {0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x0A, 0xF8, 0x41, 0xA2, 0x00, 0x00, 0x00, 0x01,
            0x68, 0xCE, 0x38, 0x80, 0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x33, 0xFF};
}

int Interrupt(void*) {
    return 0;
}
}  // namespace

TEST_CASE("A PS stream fed through the receiver's queue is demuxed as H.264", "[gb28181][gb-media]") {
    const std::string id = "34020000001320000088";
    auto& hub            = anet::vision::media::PsStreamHub::Instance();
    const auto stream    = hub.Begin(id);
    for (std::uint64_t frame = 0; frame < 30; ++frame) {
        const auto pack = Pack(Keyframe(), 90000 + frame * 3600);
        REQUIRE(stream->Push(pack.data(), pack.size()));
    }
    stream->End();

    anet::vision::media::PsDemuxStrategy strategy(2);
    CHECK_FALSE(strategy.NeedsBsf(anet::vision::media::VideoCodecType::kH264));
    AVFormatContext* context    = avformat_alloc_context();
    context->interrupt_callback = {&Interrupt, nullptr};
    REQUIRE(strategy.OpenInput(context, "gb28181://" + id) == anet::vision::util::ErrorEnum::Success);
    REQUIRE(context);
    CHECK(stream->ReaderlessSince() == std::nullopt);
    AVPacket* packet = av_packet_alloc();
    int packets      = 0;
    bool keyframe    = false;
    while (av_read_frame(context, packet) >= 0) {
        CHECK(context->streams[packet->stream_index]->codecpar->codec_id == AV_CODEC_ID_H264);
        const std::string data(reinterpret_cast<const char*>(packet->data), packet->size);
        keyframe = keyframe || data.find(std::string("\x00\x00\x01\x65", 4)) != std::string::npos;
        ++packets;
        av_packet_unref(packet);
    }
    av_packet_free(&packet);
    CHECK(packets >= 10);
    CHECK(keyframe);
    avformat_close_input(&context);
    hub.Finish(id, stream);
}

TEST_CASE("Opening a GB28181 camera with no media fails after the pull timeout", "[gb28181][gb-media]") {
    anet::vision::media::PsDemuxStrategy strategy(1);
    AVFormatContext* context    = avformat_alloc_context();
    context->interrupt_callback = {&Interrupt, nullptr};
    const auto started          = std::chrono::steady_clock::now();
    CHECK(strategy.OpenInput(context, "gb28181://34020000001320000089") ==
          anet::vision::util::ErrorEnum::DemuxOpenStreamFail);
    CHECK(std::chrono::steady_clock::now() - started >= 900ms);
    avformat_free_context(context);
}

TEST_CASE("A PS stream ends whole when its reader falls behind", "[gb28181][gb-media]") {
    anet::vision::media::PsStream stream(8);
    const std::uint8_t bytes[6] = {1, 2, 3, 4, 5, 6};
    std::uint8_t buffer[16];
    CHECK(stream.Read(buffer, sizeof(buffer), 50ms) == -1);
    REQUIRE(stream.Push(bytes, 6));
    CHECK_FALSE(stream.Push(bytes, 6));
    CHECK(stream.Overflowed());
    CHECK(stream.Ended());
    // Nothing left in an overflowed stream is handed out.
    CHECK(stream.Read(buffer, sizeof(buffer), 50ms) == 0);
    CHECK_FALSE(stream.Push(bytes, 1));

    anet::vision::media::PsStream readable(64);
    REQUIRE(readable.Push(bytes, 6));
    readable.End();
    CHECK(readable.Read(buffer, 4, 50ms) == 4);
    CHECK(readable.Read(buffer, 16, 50ms) == 2);
    CHECK(readable.Read(buffer, 16, 50ms) == 0);
    readable.AddReader();
    CHECK_FALSE(readable.ReaderlessSince().has_value());
    readable.RemoveReader();
    CHECK(readable.ReaderlessSince().has_value());
}
