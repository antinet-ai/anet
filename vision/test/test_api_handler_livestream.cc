#include "catch_amalgamated.hpp"
/*
 * test_api_handler_livestream.cc - MessageLiveStreamHandler unit tests
 *
 * A live view is described, never started, by its route (specs/0043, LIV-7).
 */
#include "api/ApiRouterInternal.h"
#include "api/MessageLiveStreamHandler.h"
#include "mock/MockLiveStreamService.h"
#include "util/ErrorCode.h"

using namespace anet::vision;

namespace {
struct LiveStreamHandlerMocks {
    test::MockLiveStreamService liveStreamSvc;
};
}  // namespace

TEST_CASE("MessageLiveStreamHandler: a request is answered with the service's live route",
          "[LiveStreamHandler]") {
    LiveStreamHandlerMocks mocks;
    MessageLiveStreamHandler handler(mocks.liveStreamSvc);

    REQUIRE_CALL(mocks.liveStreamSvc, DescribeLiveStream("ch1", "alg1", trompeloeil::_))
        .SIDE_EFFECT(_3.flvUrl = "/v1/vision/live/ch1/alg1.flv")
        .RETURN(util::ErrorEnum::Success);
    FORBID_CALL(mocks.liveStreamSvc, ViewerCreate(trompeloeil::_, trompeloeil::_));
    FORBID_CALL(mocks.liveStreamSvc, Watch(trompeloeil::_, trompeloeil::_, trompeloeil::_));

    LiveStream::MsgRequestLiveStreamRecv req{};
    req.channelId   = "ch1";
    req.algorithmId = "alg1";
    std::error_condition errc;
    auto rsp = handler.Handle(std::move(req), errc);

    REQUIRE(errc == util::ErrorEnum::Success);
    REQUIRE(rsp.resData.stream.protocol == "http-flv");
    REQUIRE(rsp.resData.stream.flvUrl == "/v1/vision/live/ch1/alg1.flv");
    const nlohmann::json answer = rsp.resData.stream;
    REQUIRE(answer == nlohmann::json{{"protocol", "http-flv"}, {"flvUrl", "/v1/vision/live/ch1/alg1.flv"}});
}

TEST_CASE("MessageLiveStreamHandler: a failure is passed on without a route", "[LiveStreamHandler]") {
    LiveStreamHandlerMocks mocks;
    MessageLiveStreamHandler handler(mocks.liveStreamSvc);

    ALLOW_CALL(mocks.liveStreamSvc, DescribeLiveStream("ch3", "", trompeloeil::_))
        .RETURN(util::ErrorEnum::CameraNotExist);

    LiveStream::MsgRequestLiveStreamRecv req{};
    req.channelId   = "ch3";
    req.algorithmId = "";
    std::error_condition errc;
    auto rsp = handler.Handle(std::move(req), errc);

    REQUIRE(errc == util::ErrorEnum::CameraNotExist);
    REQUIRE(rsp.resData.stream.flvUrl.empty());
}
