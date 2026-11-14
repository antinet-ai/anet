#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "api/ApiRouter.h"
#include "api/ApiRouterInternal.h"
#include "catch_amalgamated.hpp"
#include "mock/MockModelAuthorizationService.h"
#include "mock/MockModelService.h"
#include "mock/MockScheduleService.h"
#include "support/ApiRouterTestDependencies.h"
#include "support/ScopedPathOverride.h"
#include "support/ServiceChannelRequest.h"
#include "util/ErrorCode.h"
#include "util/Exception.h"
#include "util/MsgBaseTypes.h"  // For MessageFromType

// 为了测试，我们需要使用 ApiRouter 的基本结构
using namespace anet::vision;

TEST_CASE("ApiRouter: Actionable transfer errors retain machine-readable facts",
          "[ApiRouter][resource-policy]") {
    SECTION("storage admission") {
        std::error_condition error;
        const util::ResourceLimitError exception("Safe storage reserve reached", "upload-staging",
                                                 "model-archive", 100, 40, 20);
        const auto response = nlohmann::json::parse(detail::ErroResult(exception, error));
        REQUIRE(error == util::ErrorEnum::ResourceLimit);
        REQUIRE(response["resMsg"].size() == 1);
        const auto& message = response["resMsg"][0];
        CHECK(message["msgCode"] == "STORAGE_RESERVE_REACHED");
        CHECK(message["messageKey"] == "api.error.storageReserveReached");
        CHECK(message["details"]["requiredBytes"] == 100);
        CHECK(message["details"]["availableBytes"] == 40);
        CHECK(message["details"]["reserveBytes"] == 20);
        CHECK(message["retryable"] == true);
        CHECK(message["recommendedAction"] == "FREE_DISK_SPACE");
    }

    SECTION("encoded image capability") {
        std::error_condition error;
        const util::ImageInputLimitError exception(101, 100);
        const auto response = nlohmann::json::parse(detail::ErroResult(exception, error));
        REQUIRE(error == util::ErrorEnum::ImageContentSizeInvalid);
        REQUIRE(response["resMsg"].size() == 1);
        const auto& message = response["resMsg"][0];
        CHECK(message["msgCode"] == "IMAGE_INPUT_TOO_LARGE");
        CHECK(message["messageKey"] == "api.error.imageInputTooLarge");
        CHECK(message["details"]["actualBytes"] == 101);
        CHECK(message["details"]["limitBytes"] == 100);
        CHECK(message["recommendedAction"] == "RESIZE_OR_RECOMPRESS_IMAGE");
    }

    SECTION("decoded image capability") {
        std::error_condition error;
        const util::ImageResolutionLimitError exception(101, 100);
        const auto response = nlohmann::json::parse(detail::ErroResult(exception, error));
        REQUIRE(error == util::ErrorEnum::ImageContentSizeInvalid);
        REQUIRE(response["resMsg"].size() == 1);
        const auto& message = response["resMsg"][0];
        CHECK(message["msgCode"] == "IMAGE_RESOLUTION_TOO_LARGE");
        CHECK(message["messageKey"] == "api.error.imageResolutionTooLarge");
        CHECK(message["details"]["actualCount"] == 101);
        CHECK(message["details"]["limitCount"] == 100);
        CHECK(message["recommendedAction"] == "RESIZE_IMAGE");
    }
}

TEST_CASE("ApiRouter: Basic Routing and Dispatch", "[ApiRouter]") {
    anet::vision::test::ApiRouterTestDependencies mocks;
    // 构建 ApiRouter，来源选择 Client (通常为 HTTP 来源)
    ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);

    SECTION("Init correctly") {
        REQUIRE(router.GetMessageFrom() == anet::vision::MessageFromType::MessageFromHttp);
    }

    SECTION("InterfaceSupport handles supported and unsupported routes") {
        REQUIRE(router.SupportsRoute("/v1/vision/visionhost/PTaskCreate") == true);
        REQUIRE_FALSE(router.SupportsRoute("/gtw/vision/visionhost/PTaskCreate"));
        REQUIRE(router.SupportsRoute("/gtw/vision/visionhost/ThisRouteDefinitelyDoesNotExist") == false);
    }

    SECTION("An unsupported route is answered as not supported") {
        std::string response;
        REQUIRE_FALSE(anet::vision::test::DispatchFromService(
            router, "/gtw/vision/visionhost/SomeVirtualUnknownRoute", "{\"test\": 123}", response));
        REQUIRE(response.find("Interface Not Support") != std::string::npos);
        REQUIRE_FALSE(router.SupportsRoute("/gtw/vision/visionhost/SomeVirtualUnknownRoute"));
    }

    SECTION("A request without the caller's pseudonym fails closed") {
        std::string response;
        const std::string reqBody = R"({"msgId": "12345", "timestamp": "12345678", "data": {}})";
        const auto context        = anet::vision::test::ServiceChannelContext("/v1/vision/visionhost/PTaskCreate", "");
        REQUIRE_FALSE(router.DispatchRequest(context, reqBody, response));
        REQUIRE(response.find("Auth Failed") != std::string::npos);
    }

    SECTION("DispatchFileDownload should be able to transform local file payload") {
        REQUIRE(router.SupportsRoute("/gtw/vision/algorithm/layout/export") == true);
    }
}

TEST_CASE("ApiRouter: file responses", "[ApiRouter][file-response]") {
    anet::vision::test::ScopedPathOverride paths("/tmp/anet_vision_api_router_test", "/tmp/anet_vision_api_router_test_app");
    anet::vision::test::ApiRouterTestDependencies mocks;
    ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);

    SECTION("File exports stay on disk for the channel to send") {
        namespace fs = std::filesystem;

        const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path export_path =
            fs::path(anet::vision::path::GetTemporaryDirPath()) / ("router-export-" + suffix + ".tar.gz");
        std::ofstream(export_path, std::ios::binary) << "streamed-export";

        REQUIRE_CALL(mocks.modelSvc,
                     ExportModelConfig("model-code", "model-name", trompeloeil::_, trompeloeil::_))
            .SIDE_EFFECT(_3 = export_path.string())
            .SIDE_EFFECT(_4 = "model-name.tar.gz")
            .RETURN(util::ErrorEnum::Success);

        const auto context = anet::vision::test::ServiceChannelContext("/gtw/vision/atomic/model/exportConfig");
        RequestDispatchResponse response;
        REQUIRE(router.DispatchRequestResponse(
            context, R"({"msgId":"1","modelCode":"model-code","modelName":"model-name"})", response));
        CHECK(response.body.empty());
        CHECK(response.file_path == export_path.string());
        CHECK(response.file_name == "model-name.tar.gz");
        CHECK(response.delete_file_after_send);
        CHECK(fs::exists(export_path));

        std::error_code cleanup_error;
        fs::remove(export_path, cleanup_error);
    }

    SECTION("Model-protection requests are refused until signed bundles") {
        FORBID_CALL(mocks.modelAuthorizationSvc, CreateDeviceRequest(trompeloeil::_, trompeloeil::_));
        const auto context =
            anet::vision::test::ServiceChannelContext("/gtw/vision/System/DownloadModelAuthorizationRequest");
        RequestDispatchResponse response;
        REQUIRE(router.DispatchRequestResponse(context, R"({"msgId":"1"})", response));
        CHECK(response.file_path.empty());
        const auto body = nlohmann::json::parse(response.body);
        CHECK(body["resCode"] == kServerRspFailed);
        CHECK(response.body.find("specs/0032") != std::string::npos);
    }

    SECTION("File exports reject unmanaged paths without leaking them") {
        namespace fs = std::filesystem;

        const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path unmanaged_path =
            fs::temp_directory_path() / ("router-unmanaged-export-" + suffix + ".tar.gz");
        std::ofstream(unmanaged_path, std::ios::binary) << "must-not-leak";

        REQUIRE_CALL(mocks.modelSvc,
                     ExportModelConfig("model-code", "model-name", trompeloeil::_, trompeloeil::_))
            .SIDE_EFFECT(_3 = unmanaged_path.string())
            .SIDE_EFFECT(_4 = "model-name.tar.gz")
            .RETURN(util::ErrorEnum::Success);

        const auto context = anet::vision::test::ServiceChannelContext("/gtw/vision/atomic/model/exportConfig");
        RequestDispatchResponse response;
        REQUIRE(router.DispatchRequestResponse(
            context, R"({"msgId":"1","modelCode":"model-code","modelName":"model-name"})", response));
        CHECK(response.file_path.empty());
        CHECK_FALSE(response.delete_file_after_send);
        CHECK(response.body.find(unmanaged_path.string()) == std::string::npos);

        const auto body = nlohmann::json::parse(response.body);
        CHECK(body["resCode"] == kServerRspFailed);
        REQUIRE(body["resMsg"].size() == 1);
        CHECK(body["resMsg"][0]["messageKey"] == "api.error.FileOpenFailed");

        std::error_code cleanup_error;
        fs::remove(unmanaged_path, cleanup_error);
    }

    SECTION("File exports preserve non-exportable model policy errors") {
        REQUIRE_CALL(mocks.modelSvc,
                     ExportModelConfig("preset-model", "preset-name", trompeloeil::_, trompeloeil::_))
            .RETURN(util::ErrorEnum::DefaultCantBeExport);

        const auto context = anet::vision::test::ServiceChannelContext("/gtw/vision/atomic/model/exportConfig");
        RequestDispatchResponse response;
        REQUIRE(router.DispatchRequestResponse(
            context, R"({"msgId":"1","modelCode":"preset-model","modelName":"preset-name"})", response));
        CHECK(response.file_path.empty());
        CHECK_FALSE(response.delete_file_after_send);

        const auto body = nlohmann::json::parse(response.body);
        CHECK(body["resCode"] == kServerRspFailed);
        REQUIRE(body["resMsg"].size() == 1);
        CHECK(body["resMsg"][0]["messageKey"] == "api.error.DefaultCantBeExport");
    }
}

TEST_CASE("ApiRouter: only the service channel with a pseudonym reaches a handler", "[ApiRouter][auth]") {
    anet::vision::test::ApiRouterTestDependencies mocks;
    std::vector<anet::vision::MsgScheduleTemplate> no_schedules;
    ALLOW_CALL(mocks.scheduleSvc, Query(trompeloeil::_, trompeloeil::_, trompeloeil::_, trompeloeil::_))
        .RETURN(no_schedules);
    const std::string body = R"({"msgId": "123", "data": {}})";
    std::string response;

    SECTION("A service channel request with the caller's pseudonym is admitted") {
        ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
        REQUIRE(anet::vision::test::DispatchFromService(router, "/gtw/vision/schedule/Page", body, response));
        REQUIRE(response.find("Auth Failed") == std::string::npos);
    }

    SECTION("A service channel request without a pseudonym is refused") {
        ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
        const auto context = anet::vision::test::ServiceChannelContext("/gtw/vision/schedule/Page", "");
        REQUIRE_FALSE(router.DispatchRequest(context, body, response));
        REQUIRE(response.find("Auth Failed") != std::string::npos);
    }

    SECTION("HTTP and MQTT requests are refused, whichever router receives them") {
        for (const auto source :
             {anet::vision::MessageFromType::MessageFromHttp, anet::vision::MessageFromType::MessageFromMqtt}) {
            ApiRouter router(source);
            for (const auto transport : {RequestTransport::kHttp, RequestTransport::kMqtt}) {
                auto context      = anet::vision::test::ServiceChannelContext("/gtw/vision/schedule/Page");
                context.transport = transport;
                response.clear();
                REQUIRE_FALSE(router.DispatchRequest(context, body, response));
                REQUIRE(response.find("Auth Failed") != std::string::npos);
            }
        }
    }

    SECTION("Probe is no longer anonymous") {
        ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
        auto context      = anet::vision::test::ServiceChannelContext("/v1/vision/visionhost/Probe");
        context.transport = RequestTransport::kHttp;
        REQUIRE_FALSE(router.DispatchRequest(context, "{}", response));
        REQUIRE(anet::vision::test::DispatchFromService(router, "/v1/vision/visionhost/Probe", "{}", response));
    }

    SECTION("The imported login and the console duplicates are gone") {
        ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
        for (const auto* removed : {"/gtw/vision/login/DoLogin", "/gtw/vision/login/ModifyPassword",
                                    "/gtw/vision/visionhost/PTaskCreate", "/gtw/vision/visionhost/PTaskCancle",
                                    "/gtw/vision/visionhost/PTaskDetectPic"}) {
            REQUIRE_FALSE(router.SupportsRoute(removed));
        }
        REQUIRE(router.SupportsRoute("/v1/vision/visionhost/PTaskCreate"));
    }

    SECTION("Preflight of a non-route request needs the service channel too") {
        ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
        auto context = anet::vision::test::ServiceChannelContext("/logs/anet_vision.log");
        REQUIRE(router.InspectRequest(context, false) == RequestAdmission::kAllowed);
        REQUIRE(router.InspectRequest(context, true) == RequestAdmission::kRouteNotFound);

        context.transport = RequestTransport::kHttp;
        REQUIRE(router.InspectRequest(context, false) == RequestAdmission::kUnauthorized);
    }
}

TEST_CASE("ApiRouter: routes held back for a later spec answer with that spec", "[ApiRouter][refused]") {
    anet::vision::test::ApiRouterTestDependencies mocks;
    ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);

    const std::vector<std::pair<const char*, const char*>> refused{
        {"/gtw/vision/atomic/Model/Upload", "specs/0032"},
        {"/gtw/vision/atomic/Model/Add", "specs/0032"},
        {"/gtw/vision/atomic/Model/ImportModel", "specs/0032"},
        {"/gtw/vision/System/InstallModelAuthorization", "specs/0032"},
        {"/gtw/vision/System/DownloadModelAuthorizationRequest", "specs/0032"},
        {"/gtw/vision/System/Upgrade", "specs/0036"},
        {"/gtw/vision/System/CheckUpgradeSpace", "specs/0036"},
        {"/gtw/vision/Camera/Gb28181Manage", "specs/0035"},
        {"/gtw/vision/LiveStream/RequestLiveStream", "specs/0035"},
        {"/gtw/vision/LiveStream/StreamKeepAlive", "specs/0035"},
        {"/gtw/vision/LiveStream/StreamStop", "specs/0035"},
        {"/gtw/vision/Network/ModifyNetCard", "specs/0033"},
        {"/gtw/vision/Network/ModifyNetDns", "specs/0033"},
        {"/gtw/vision/System/NtpDate", "specs/0033"},
        {"/gtw/vision/System/ModifyTime", "specs/0033"},
        {"/gtw/vision/System/ResetSystem", "specs/0033"},
        {"/gtw/vision/System/ModifyDevRestartParam", "specs/0033"},
        {"/gtw/vision/System/ResetDevRestartParam", "specs/0033"},
        {"/gtw/vision/System/ModifyRunModeParam", "specs/0033"},
    };
    for (const auto& [route, spec] : refused) {
        INFO(route);
        REQUIRE(router.SupportsRoute(route));
        std::string response;
        REQUIRE(anet::vision::test::DispatchFromService(router, route, R"({"msgId":"1"})", response));
        const auto body = nlohmann::json::parse(response);
        CHECK(body["resCode"] == kServerRspFailed);
        CHECK(response.find(spec) != std::string::npos);
    }
}

TEST_CASE("ApiRouter: the service channel router registers exactly the listed routes", "[ApiRouter][routes]") {
    anet::vision::test::ApiRouterTestDependencies mocks;
    ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);

    std::set<std::string> listed;
    std::ifstream file(std::string(ANET_VISION_SOURCE_DIR) + "/config/service-channel-routes.txt");
    REQUIRE(file);
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const std::string router_path =
            line.rfind("visionhost/", 0) == 0 ? "/v1/vision/" + line : "/gtw/vision/" + line;
        REQUIRE(listed.insert(router_path).second);
    }

    const auto routes = router.RegisteredRoutes();
    const std::set<std::string> registered(routes.begin(), routes.end());
    std::vector<std::string> unlisted;
    std::set_difference(registered.begin(), registered.end(), listed.begin(), listed.end(),
                        std::back_inserter(unlisted));
    std::vector<std::string> unregistered;
    std::set_difference(listed.begin(), listed.end(), registered.begin(), registered.end(),
                        std::back_inserter(unregistered));
    INFO("registered but not listed: " << nlohmann::json(unlisted).dump());
    INFO("listed but not registered: " << nlohmann::json(unregistered).dump());
    CHECK(unlisted.empty());
    CHECK(unregistered.empty());
    CHECK(registered.size() == 187);
}

TEST_CASE("ApiRouter: alarm deletion needs the caller's pseudonym and returns per-event results",
          "[ApiRouter][alarm-delete]") {
    anet::vision::test::ApiRouterTestDependencies mocks;
    ApiRouter router(anet::vision::MessageFromType::MessageFromHttp);
    std::string response;
    SECTION("The route refuses a request without a pseudonym") {
        const auto context = anet::vision::test::ServiceChannelContext("/gtw/vision/event/delete", "");
        REQUIRE_FALSE(router.DispatchRequest(context, R"({"ids":["a"]})", response));
        CHECK(response.find("Auth Failed") != std::string::npos);
    }
    SECTION("Valid request carries the structured deletion result") {
        service::AlarmDeleteResult result;
        result.deletedIds  = {"a"};
        result.failedItems = {{"b", "RECORDING"}};
        REQUIRE_CALL(mocks.alarmRecordSvc, DeleteEvents(std::vector<std::string>{"a", "b"})).RETURN(result);
        REQUIRE(anet::vision::test::DispatchFromService(router, "/gtw/vision/event/delete", R"({"ids":["a","b"]})",
                                                        response));
        const auto body = nlohmann::json::parse(response);
        CHECK(body["resCode"] == kServerRspSuccess);
        CHECK(body["resData"]["deletedIds"] == nlohmann::json::array({"a"}));
        CHECK(body["resData"]["failedItems"][0]["reason"] == "RECORDING");
    }
    SECTION("Malformed JSON cannot invoke deletion") {
        REQUIRE(anet::vision::test::DispatchFromService(router, "/gtw/vision/event/delete", R"({"ids":[1]})",
                                                        response));
        const auto body = nlohmann::json::parse(response);
        CHECK(body["resCode"] == kServerRspFailed);
    }
}
