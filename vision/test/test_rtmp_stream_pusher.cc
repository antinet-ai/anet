#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

extern "C" {
#include "libavutil/intfloat.h"
#include "libavutil/intreadwrite.h"
}

#include "catch_amalgamated.hpp"
#include "flow/stream/RtmpStreamPusher.h"
#include "util/LiveFlvHub.h"

TEST_CASE("RtmpStreamPusher rejects empty frames concurrently", "[rtmp][concurrency]") {
    {
        anet::vision::RtmpStreamPusher pusher(anet::vision::media::VideoCodecType::kH264,
                                              std::make_shared<anet::vision::LiveFlvHub>(), 640, 480, 25.0F);
        uint8_t byte = 0;
        std::vector<std::thread> producers;
        for (int i = 0; i < 4; ++i) {
            producers.emplace_back([&pusher, &byte]() {
                for (int frame = 0; frame < 5; ++frame) {
                    pusher.PushFrame(nullptr, 1);
                    pusher.PushFrame(&byte, 0);
                }
            });
        }
        for (auto& producer : producers) {
            producer.join();
        }

        REQUIRE_FALSE(pusher.WaitReady(std::chrono::milliseconds(1)));
        REQUIRE(pusher.GetProcInfo().recvFrames == 0);
    }
}

TEST_CASE("RtmpStreamPusher accepts a valid small startup keyframe", "[rtmp][regression]") {
    const auto [width, height, fps, expected_width, expected_height, expected_fps] =
        GENERATE(table<int, int, float, double, double, double>({{640, 480, 25.0F, 640, 480, 25},
                                                                 {1920, 1088, 30.0F, 1920, 1088, 30},
                                                                 {1921, 720, 30.0F, 1920, 1080, 30},
                                                                 {1280, 1089, 30.0F, 1920, 1080, 30},
                                                                 {16, 16, 1.0F, 1920, 1080, 1},
                                                                 {640, 480, 0.0F, 1920, 1080, 25},
                                                                 {640, 480, 0.05F, 1920, 1080, 0.05}}));
    CAPTURE(width, height, fps);
    auto hub    = std::make_shared<anet::vision::LiveFlvHub>();
    auto reader = std::make_shared<anet::vision::LiveFlvReader>(1 << 20, [] {});
    hub->Subscribe(reader);

    // Decodable Annex-B H.264 access unit generated from one 16x16 black frame
    // (SPS, PPS and IDR). Small keyframes are valid for low-resolution or
    // low-complexity scenes and must not be rejected by an arbitrary threshold.
    const std::vector<std::uint8_t> small_keyframe{
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xc0, 0x0a, 0xda, 0x7b, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00,
        0x10, 0x00, 0x00, 0x03, 0x00, 0x28, 0xf1, 0x22, 0x6a, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x0f,
        0xc8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x3a, 0x26, 0x28, 0x00, 0x09, 0x02, 0xe0,
    };
    REQUIRE(small_keyframe.size() < 1024);

    std::string written;
    {
        anet::vision::RtmpStreamPusher pusher(anet::vision::media::VideoCodecType::kH264, hub, width, height, fps);
        SECTION("constructor attributes") {}
        SECTION("attribute updates preserve the established codec configuration") {
            pusher.SetVideoAttr(1280, 720, 60.0F);
            pusher.SetVideoAttr(0, 0, 0.0F);
        }
        pusher.PushFrame(small_keyframe.data(), small_keyframe.size());

        REQUIRE(pusher.WaitReady(std::chrono::milliseconds(100)));
        written = reader->Take(1 << 20);
        CHECK(pusher.GetProcInfo().recvFrames == 1);
        CHECK(pusher.GetProcInfo().sendFrames == 1);

        pusher.Stop();
        pusher.Stop();
        pusher.PushFrame(small_keyframe.data(), small_keyframe.size());
        CHECK_FALSE(pusher.IsReady());
        CHECK_FALSE(pusher.WaitReady(std::chrono::milliseconds(1)));
        CHECK(pusher.GetProcInfo().recvFrames == 1);
        CHECK(pusher.GetProcInfo().sendFrames == 1);
    }

    // Stopping the publisher ended the reader, which keeps nothing pending.
    CHECK(reader->Ended() == anet::vision::LiveEnd::kStopped);
    const std::string output = written;
    REQUIRE(output.rfind("FLV", 0) == 0);
    const auto check_metadata = [&](const std::string& name, double value) {
        // Check AMF number entries in the emitted FLV header, before a decoder
        // can replace its dimensions with the tiny frame's SPS dimensions.
        std::string entry(2, '\0');
        AV_WB16(entry.data(), name.size());
        entry += name;
        entry.push_back('\0');
        uint8_t number[8];
        AV_WB64(number, av_double2int(value));
        entry.append(reinterpret_cast<const char*>(number), sizeof(number));
        INFO("FLV metadata: " << name << "=" << value);
        CHECK(output.find(entry) != std::string::npos);
    };
    check_metadata("width", expected_width);
    check_metadata("height", expected_height);
    check_metadata("framerate", expected_fps);
}

TEST_CASE("Live readers of one publisher get the header and then whole tags from a keyframe",
          "[rtmp][live]") {
    const std::vector<std::uint8_t> keyframe{
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xc0, 0x0a, 0xda, 0x7b, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00,
        0x10, 0x00, 0x00, 0x03, 0x00, 0x28, 0xf1, 0x22, 0x6a, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x0f,
        0xc8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x3a, 0x26, 0x28, 0x00, 0x09, 0x02, 0xe0,
    };
    auto hub   = std::make_shared<anet::vision::LiveFlvHub>();
    auto early = std::make_shared<anet::vision::LiveFlvReader>(1 << 20, [] {});
    hub->Subscribe(early);
    anet::vision::RtmpStreamPusher pusher(anet::vision::media::VideoCodecType::kH264, hub, 640, 480, 25.0F);
    pusher.PushFrame(keyframe.data(), keyframe.size());
    REQUIRE(pusher.WaitReady(std::chrono::milliseconds(100)));
    const std::string first = early->Take(1 << 20);

    // FLV: a 9-byte file header and PreviousTagSize0, then tags of an 11-byte
    // header, the body and a 4-byte PreviousTagSize.
    const auto tags = [](const std::string& stream) {
        std::vector<std::pair<std::uint8_t, std::string>> found;
        std::size_t at = 13;
        while (at + 11 <= stream.size()) {
            const auto size = (static_cast<std::size_t>(static_cast<std::uint8_t>(stream[at + 1])) << 16) |
                              (static_cast<std::size_t>(static_cast<std::uint8_t>(stream[at + 2])) << 8) |
                              static_cast<std::size_t>(static_cast<std::uint8_t>(stream[at + 3]));
            REQUIRE(at + 11 + size + 4 <= stream.size());
            found.emplace_back(static_cast<std::uint8_t>(stream[at]), stream.substr(at + 11, size));
            at += 11 + size + 4;
        }
        REQUIRE(at == stream.size());
        return found;
    };
    const auto early_tags = tags(first);
    REQUIRE(first.rfind("FLV", 0) == 0);
    REQUIRE(early_tags.size() >= 2);
    const auto header_bytes = first.size() - (11 + early_tags.back().second.size() + 4);

    auto late = std::make_shared<anet::vision::LiveFlvReader>(1 << 20, [] {});
    hub->Subscribe(late);
    REQUIRE(late->Take(1 << 20) == first.substr(0, header_bytes));
    pusher.PushFrame(keyframe.data(), keyframe.size());
    const std::string next_early = early->Take(1 << 20);
    const std::string late_frames = late->Take(1 << 20);
    REQUIRE(late_frames == next_early);
    const auto late_tags = tags(first.substr(0, header_bytes) + late_frames);
    REQUIRE(late_tags.back().first == 9);
    // A video tag's first byte holds the frame type: 1 is a keyframe.
    REQUIRE((static_cast<std::uint8_t>(late_tags.back().second.front()) >> 4) == 1);
}
