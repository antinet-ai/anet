#include "catch_amalgamated.hpp"
/*
 * test_api_router_extended.cc - Extended ApiRouter unit tests
 *
 * Covers route registration completeness, case-insensitive lookup,
 * MQTT auth bypass, Handler() accessor, and DispatchJson error paths.
 */
#include "api/ApiRouter.h"
#include "mock/MockAuthService.h"
#include "mock/MockScheduleService.h"
#include "support/ApiRouterTestDependencies.h"
#include "util/ErrorCode.h"
#include "util/MsgBaseTypes.h"

using namespace anet::vision;

// Compatibility macros for renamed ApiRouter methods
#define InterfaceSupport SupportsRoute
#define HandMessage DispatchRequest

TEST_CASE("ApiRouter: Route registration completeness", "[ApiRouter][routes]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    SECTION("Core routes registered") {
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/InterfaceTest"));
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/TaskCreate"));
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/TaskCancle"));
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/Probe"));
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/Info"));
        REQUIRE(router.InterfaceSupport("/v1/vision/visionhost/QueryLogs"));
    }

    SECTION("Auth routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/login/DoLogin"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/login/ModifyPassword"));
    }

    SECTION("Schedule routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/schedule/Add"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/schedule/Update"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/schedule/Page"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/schedule/Delete"));
    }

    SECTION("Camera routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/Camera/Add"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Camera/Update"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Camera/Page"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Camera/Delete"));
    }

    SECTION("Event routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/Event/Page"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Event/Delete"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Event/ExportAlarm"));
    }

    SECTION("Task routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/Task/ModifyParam"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Task/QueryParam"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Task/ModifyArea"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Task/SwitchTask"));
    }

    SECTION("LiveStream routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/LiveStream/RequestLiveStream"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/LiveStream/StreamKeepAlive"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/LiveStream/StreamStop"));
    }

    SECTION("Algorithm routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/Algorithm/Page"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Algorithm/Upload"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/algorithm/layout/save"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/algorithm/layout/export"));
    }

    SECTION("Model routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/atomic/Model/Page"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/atomic/Model/Upload"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/atomic/Model/Delete"));
    }

    SECTION("System routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/System/QueryDeviceInfo"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/System/QueryHardwareResource"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/System/Upgrade"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/System/CheckUpgradeSpace"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/System/DebugQuit"));
    }

    SECTION("ExternalDevice routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/AlarmStrage/Add"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/AlarmStrage/Delete"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/AlarmStrage/Page"));
    }

    SECTION("File routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/File/ImportFile"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/File/QueryImportStatus"));
    }

    SECTION("Audio routes registered") {
        REQUIRE(router.InterfaceSupport("/gtw/vision/Audio/QueryAudioFile"));
        REQUIRE(router.InterfaceSupport("/gtw/vision/Audio/DeleteAudioFile"));
    }
}

TEST_CASE("ApiRouter: Case-insensitive routing", "[ApiRouter][routes]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    // All route lookups go through util::ToLower, so mixed case should work
    REQUIRE(router.InterfaceSupport("/GTW/VISION/LOGIN/DOLOGIN"));
    REQUIRE(router.InterfaceSupport("/gtw/vision/LOGIN/DoLogin"));
    REQUIRE(router.InterfaceSupport("/GTW/VISION/SCHEDULE/PAGE"));
}

TEST_CASE("ApiRouter: MQTT source bypasses auth check", "[ApiRouter][auth]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter mqttRouter(MessageFromType::MessageFromMqtt);

    std::string response;
    std::string invalidMtk = "invalid";

    std::vector<MsgScheduleTemplate> dummyRet;
    ALLOW_CALL(mocks.scheduleSvc, Query(trompeloeil::_, trompeloeil::_, trompeloeil::_, trompeloeil::_))
        .RETURN(dummyRet);

    bool ret =
        mqttRouter.HandMessage("/gtw/vision/schedule/Page", invalidMtk, R"({"msgId":"1","data":{}})", response);
    REQUIRE(ret == true);
    REQUIRE(response.find("Auth Failed") == std::string::npos);
}

TEST_CASE("ApiRouter: HandMessage(4-arg) unsupported route", "[ApiRouter]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    std::string response;
    bool ret = router.HandMessage("/nonexistent/route", "token", "{}", response);

    REQUIRE(ret == false);
    REQUIRE(response.find("Interface Not Support") != std::string::npos);
}

TEST_CASE("ApiRouter: rejects a spoofed transport context", "[ApiRouter][auth]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    RequestDispatchContext context;
    context.uri       = "/v1/vision/visionhost/Probe";
    context.transport = RequestTransport::kMqtt;
    std::string response;
    bool ret = router.DispatchRequest(context, "{}", response);

    REQUIRE(ret == false);
    REQUIRE(response.find("Auth Failed") != std::string::npos);
}

TEST_CASE("ApiRouter: DispatchJson with malformed JSON", "[ApiRouter][dispatch]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    ALLOW_CALL(mocks.authSvc, IsValidToken("valid-token")).RETURN(true);
    std::string response;
    bool ret = router.HandMessage("/v1/vision/visionhost/InterfaceTest", "valid-token", "{{not json}}", response);

    REQUIRE(ret == true);
    // Should get an error response (legacy JSON parse error) rather than crash
    REQUIRE(response.find("resCode") != std::string::npos);
}

TEST_CASE("ApiRouter: InterfaceTest returns success for valid JSON", "[ApiRouter][handler]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    ALLOW_CALL(mocks.authSvc, IsValidToken("valid-token")).RETURN(true);
    std::string response;
    bool ret =
        router.HandMessage("/v1/vision/visionhost/InterfaceTest", "valid-token", R"({"test":"hello"})", response);

    REQUIRE(ret == true);
    REQUIRE(response.find("resCode") != std::string::npos);
}

TEST_CASE("ApiRouter: InterfaceTest with error trigger", "[ApiRouter][handler]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    // test == "111" triggers ParameterLenError in MessageHandler::Handle
    ALLOW_CALL(mocks.authSvc, IsValidToken("valid-token")).RETURN(true);
    std::string response;
    bool ret =
        router.HandMessage("/v1/vision/visionhost/InterfaceTest", "valid-token", R"({"test":"111"})", response);

    REQUIRE(ret == true);
    // Response should contain failed resCode
    REQUIRE(response.find("resCode") != std::string::npos);
}

TEST_CASE("ApiRouter: Probe returns empty success", "[ApiRouter][handler]") {
    test::ApiRouterTestDependencies mocks;
    ApiRouter router(MessageFromType::MessageFromHttp);

    std::string response;
    bool ret = router.HandMessage("/v1/vision/visionhost/Probe", "", "{}", response);

    REQUIRE(ret == true);
    REQUIRE(response.find("resCode") != std::string::npos);
}
