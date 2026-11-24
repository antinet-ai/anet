#include <any>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "catch_amalgamated.hpp"
#include "util/Exception.h"
#include "util/ProcessShutdown.h"
#include "util/TimeUtil.h"

#define private public
#include "flow/stream/StreamViewer.h"
#include "media/PreviewPipelineMetrics.h"
#include "service/media/impl/LiveStreamServiceImpl.h"
#undef private

#include "flow/channel/AlgChannel.h"
#include "mock/MockAppInfoService.h"
#include "mock/MockCameraService.h"
#include "support/MockDefaults.h"
#include "support/ScopedServiceOverride.h"

using namespace anet::vision::service;

namespace {

struct LiveStreamDependencies {
    anet::vision::test::MockCameraService cameraSvc;
    anet::vision::test::MockAppInfoService appInfoSvc;
    anet::vision::test::NamedExpectations expectations;
    anet::vision::test::ScopedServiceOverride<ICameraTaskConfig> cameraTaskConfig{cameraSvc};
    anet::vision::test::ScopedServiceOverride<ICameraChannelQuery> cameraChannelQuery{cameraSvc};
    anet::vision::test::ScopedServiceOverride<IAppInfoService> appInfo{appInfoSvc};

    LiveStreamDependencies() {
        anet::vision::test::AllowPreviewChannelDefaults(cameraSvc, expectations);
        expectations.push_back(NAMED_ALLOW_CALL(appInfoSvc, GetNumber()).RETURN(1));
    }
};

}  // namespace

TEST_CASE("LiveStreamServiceImpl: video stream management core logic", "[live-stream]") {
    LiveStreamDependencies mocks;
    LiveStreamServiceImpl sut;

    SECTION("ViewerCreate returns CameraNotExist when the channel does not exist") {
        ALLOW_CALL(mocks.cameraSvc, GetChannelInst(trompeloeil::_)).RETURN(nullptr);
        REQUIRE(sut.ViewerCreate("non_exist_channel", "alg_code") == anet::vision::util::ErrorEnum::CameraNotExist);
        auto reader = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
        REQUIRE(sut.Watch("non_exist_channel", "alg_code", reader) == anet::vision::util::ErrorEnum::CameraNotExist);
        anet::vision::LiveStream::LiveStreamInfo streamInfo;
        REQUIRE(sut.DescribeLiveStream("non_exist_channel", "", streamInfo) ==
                anet::vision::util::ErrorEnum::CameraNotExist);
        CHECK(streamInfo.flvUrl.empty());
    }

    SECTION("ViewerCreate rejects an algorithm not bound to the channel") {
        anet::vision::ActionNode dummyAction;
        auto mockChannel =
            std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", dummyAction, "rtsp://url");
        ALLOW_CALL(mocks.cameraSvc, GetChannelInst("channel_1")).RETURN(mockChannel);
        ALLOW_CALL(mocks.cameraSvc, GetTasks("channel_1"))
            .RETURN(std::vector<anet::vision::service::camera::CameraTaskDto>{});

        REQUIRE(sut.ViewerCreate("channel_1", "invalid_alg") == anet::vision::util::ErrorEnum::TaskNotExist);
    }

    SECTION("ViewerCreate quickly rejects a stopped OSD task") {
        anet::vision::ActionNode dummyAction;
        auto mockChannel =
            std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", dummyAction, "rtsp://url");
        ALLOW_CALL(mocks.cameraSvc, GetChannelInst("channel_1")).RETURN(mockChannel);
        anet::vision::service::camera::CameraTaskDto task;
        task.algorithmCode = "alg_code";
        task.enable        = false;
        ALLOW_CALL(mocks.cameraSvc, GetTasks("channel_1"))
            .RETURN(std::vector<anet::vision::service::camera::CameraTaskDto>{task});
        FORBID_CALL(mocks.cameraSvc, AcquirePreviewChannel(trompeloeil::_));

        REQUIRE(sut.ViewerCreate("channel_1", "alg_code") == anet::vision::util::ErrorEnum::ActionStop);
    }

    SECTION("DescribeLiveStream answers the service's live route and starts nothing") {
        anet::vision::ActionNode dummyAction;
        auto mockChannel =
            std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", dummyAction, "rtsp://url");
        ALLOW_CALL(mocks.cameraSvc, GetChannelInst("channel_1")).RETURN(mockChannel);
        anet::vision::service::camera::CameraTaskDto task;
        task.algorithmCode = "77777";
        task.enable        = true;
        ALLOW_CALL(mocks.cameraSvc, GetTasks("channel_1"))
            .RETURN(std::vector<anet::vision::service::camera::CameraTaskDto>{task});
        FORBID_CALL(mocks.cameraSvc, AcquirePreviewChannel(trompeloeil::_));

        anet::vision::LiveStream::LiveStreamInfo with_task;
        REQUIRE(sut.DescribeLiveStream("channel_1", "77777", with_task) == anet::vision::util::ErrorEnum::Success);
        CHECK(with_task.protocol == "http-flv");
        CHECK(with_task.flvUrl == "/v1/vision/live/channel_1/77777.flv");
        anet::vision::LiveStream::LiveStreamInfo raw;
        REQUIRE(sut.DescribeLiveStream("channel_1", "", raw) == anet::vision::util::ErrorEnum::Success);
        CHECK(raw.flvUrl == "/v1/vision/live/channel_1/-.flv");
        std::shared_lock<std::shared_mutex> lock(sut.mtx_);
        CHECK(sut.viewers_.empty());
    }

    SECTION("Unwatch removes the reader from its viewer and ends it") {
        anet::vision::ActionNode action;
        auto channel = std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", action, "rtsp://url");
        auto viewer  = std::make_shared<anet::vision::StreamViewer>(channel, "channel_1", "");
        viewer->UpViewerNum();
        sut.viewers_.push_back(viewer);
        auto first  = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
        auto second = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
        viewer->Hub()->Subscribe(first);
        viewer->Hub()->Subscribe(second);
        ALLOW_CALL(mocks.cameraSvc, ReleasePreviewChannel("channel_1"));

        sut.Unwatch("channel_1", "", first);
        CHECK(first->Ended() == anet::vision::LiveEnd::kCancelled);
        CHECK(viewer->Hub()->ReaderCount() == 1);
        CHECK_FALSE(viewer->stopped_.load());

        sut.Unwatch("channel_1", "", second);
        CHECK(viewer->stopped_.load());
        CHECK(sut.viewers_.empty());
    }

    SECTION("ViewerDelete safely handles a nonexistent viewer") {
        REQUIRE(sut.ViewerDelete("non_exist_channel", "alg_code") == true);
    }

    SECTION("A starting stream with several clients is cancelled only when the last client leaves") {
        auto gate                    = std::make_shared<LiveStreamServiceImpl::ViewerStartGate>();
        gate->participants           = 2;
        gate->channel_id             = "pending_channel";
        gate->channel_lease_acquired = true;
        const std::string key        = "pending_channel\npending_alg";
        sut.starting_viewers_[key]   = gate;
        REQUIRE_CALL(mocks.cameraSvc, ReleasePreviewChannel("pending_channel"));

        REQUIRE(sut.ViewerDelete("pending_channel", "pending_alg"));
        REQUIRE(gate->participants == 1);
        REQUIRE_FALSE(gate->cancelled);

        REQUIRE(sut.ViewerDelete("pending_channel", "pending_alg"));
        REQUIRE(gate->participants == 0);
        REQUIRE(gate->cancelled);
        REQUIRE_FALSE(gate->channel_lease_acquired);
    }

    SECTION("Last ready viewer releases its preview lease exactly once") {
        anet::vision::ActionNode action;
        auto channel = std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", action, "rtsp://url");
        auto viewer  = std::make_shared<anet::vision::StreamViewer>(channel, "channel_1", "");
        viewer->UpViewerNum();
        sut.viewers_.push_back(viewer);
        int released = 0;
        ALLOW_CALL(mocks.cameraSvc, ReleasePreviewChannel("channel_1")).LR_SIDE_EFFECT(++released);

        REQUIRE(sut.ViewerDelete("channel_1", ""));
        CHECK(released == 0);
        CHECK(sut.viewers_.size() == 1);
        CHECK_FALSE(viewer->stopped_.load());

        REQUIRE(sut.ViewerDelete("channel_1", ""));
        CHECK(released == 1);
        CHECK(sut.viewers_.empty());
        CHECK(viewer->stopped_.load());

        REQUIRE(sut.ViewerDelete("channel_1", ""));
        sut.Stop();
        CHECK(released == 1);
    }

    SECTION("The watchdog releases a viewer whose publisher failed and ends its readers") {
        anet::vision::ActionNode dummyAction;
        auto mockChannel =
            std::make_shared<anet::vision::AlgChannel>("channel_1", "task_1", dummyAction, "rtsp://url");
        ALLOW_CALL(mocks.cameraSvc, GetChannelInst("channel_1")).RETURN(mockChannel);
        ALLOW_CALL(mocks.cameraSvc, ReleasePreviewChannel("channel_1"));

        auto viewer = std::make_shared<anet::vision::StreamViewer>(mockChannel, "channel_1", "alg_1");
        REQUIRE_FALSE(viewer->IsPublishReady());
        auto reader = std::make_shared<anet::vision::LiveFlvReader>(1024, [] {});
        viewer->Hub()->Subscribe(reader);
        {
            std::unique_lock<std::shared_mutex> lock(sut.mtx_);
            sut.viewers_.push_back(viewer);
        }

        sut.CheckAliveTasks();

        {
            std::shared_lock<std::shared_mutex> lock(sut.mtx_);
            REQUIRE(sut.viewers_.empty());
        }
        CHECK(reader->Ended() == anet::vision::LiveEnd::kStopped);
    }
}

TEST_CASE("LiveStreamServiceImpl: Stop is idempotent and rejects new viewer work",
          "[live-stream][lifecycle]") {
    LiveStreamServiceImpl sut;
    REQUIRE_NOTHROW(sut.Stop());
    REQUIRE_NOTHROW(sut.Stop());

    anet::vision::LiveStream::LiveStreamInfo stream_info;
    REQUIRE(sut.ViewerCreate("channel", "algorithm") == anet::vision::util::ErrorEnum::SysErr);
    REQUIRE(sut.DescribeLiveStream("channel", "algorithm", stream_info) == anet::vision::util::ErrorEnum::SysErr);
    REQUIRE(sut.ViewerDelete("channel", "algorithm"));
    REQUIRE_NOTHROW(sut.SetViewCounts(1));
}

TEST_CASE("Process shutdown rejects preview leases and new demux workers",
          "[live-stream][lifecycle][process-shutdown]") {
    struct ResetShutdown {
        ~ResetShutdown() {
            anet::vision::util::ProcessShutdown::ResetForStartup();
        }
    } reset;
    LiveStreamDependencies mocks;
    LiveStreamServiceImpl sut;
    anet::vision::AlgChannelDemux demux("shutdown_fixture");
    FORBID_CALL(mocks.cameraSvc, GetChannelInst(trompeloeil::_));
    FORBID_CALL(mocks.cameraSvc, AcquirePreviewChannel(trompeloeil::_));

    anet::vision::util::ProcessShutdown::Request();
    anet::vision::ActionNode action;
    anet::vision::AlgChannel channel("shutdown_channel", "shutdown_task", action, "");
    CHECK_FALSE(channel.Start());
    CHECK(sut.ViewerCreate("channel", "") == anet::vision::util::ErrorEnum::SysErr);
    demux.Start();
    CHECK(demux.GetStatus() == anet::vision::util::ErrorEnum::ActionReady);
    CHECK(sut.ViewerDelete("channel", ""));
    REQUIRE_NOTHROW(sut.Stop());
}
