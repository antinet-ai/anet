#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "catch_amalgamated.hpp"
#include "util/LiveFlvHub.h"

namespace {
void Write(anet::vision::LiveFlvHub& hub, const std::string& bytes) {
    hub.Write(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
}
}  // namespace

TEST_CASE("A reader that joins before the header gets it, then tags from the next keyframe", "[live-hub]") {
    anet::vision::LiveFlvHub hub;
    std::atomic<int> changes{0};
    auto reader = std::make_shared<anet::vision::LiveFlvReader>(1024, [&changes] { ++changes; });
    hub.Subscribe(reader);
    Write(hub, "HDR");
    CHECK_FALSE(reader->HasPending());
    hub.HeaderWritten();
    hub.BeginPacket(false);
    Write(hub, "p0;");
    hub.BeginPacket(true);
    Write(hub, "k1;");
    hub.BeginPacket(false);
    Write(hub, "p2;");
    CHECK(reader->Take(2) == "HD");
    CHECK(reader->Take(100) == "Rk1;p2;");
    CHECK(changes.load() >= 3);
    CHECK(hub.ReaderCount() == 1);
}

TEST_CASE("A reader past its bound is ended behind while another keeps reading", "[live-hub]") {
    anet::vision::LiveFlvHub hub;
    Write(hub, "HDR");
    hub.HeaderWritten();
    auto slow = std::make_shared<anet::vision::LiveFlvReader>(10, [] {});
    auto fast = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
    hub.Subscribe(slow);
    hub.Subscribe(fast);
    for (int tag = 0; tag < 3; ++tag) {
        hub.BeginPacket(true);
        Write(hub, "tag" + std::to_string(tag) + ";");
    }
    CHECK(slow->Ended() == anet::vision::LiveEnd::kBehind);
    CHECK_FALSE(slow->HasPending());
    CHECK(fast->Ended() == anet::vision::LiveEnd::kNone);
    CHECK(fast->Take(1024) == "HDRtag0;tag1;tag2;");
    hub.BeginPacket(true);
    Write(hub, "tag3;");
    CHECK(fast->Take(1024) == "tag3;");
}

TEST_CASE("Stopping the publisher ends every reader and forgets the header", "[live-hub]") {
    anet::vision::LiveFlvHub hub;
    Write(hub, "OLD");
    hub.HeaderWritten();
    auto reader = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
    hub.Subscribe(reader);
    hub.EndAll(anet::vision::LiveEnd::kStopped);
    CHECK(reader->Ended() == anet::vision::LiveEnd::kStopped);
    CHECK(hub.ReaderCount() == 0);
    reader->End(anet::vision::LiveEnd::kCancelled);
    CHECK(reader->Ended() == anet::vision::LiveEnd::kStopped);

    auto next = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
    hub.Subscribe(next);
    Write(hub, "NEW");
    hub.HeaderWritten();
    CHECK(next->Take(100) == "NEW");
}
