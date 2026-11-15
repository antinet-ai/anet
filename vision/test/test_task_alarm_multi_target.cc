// clang-format off
#include "catch_amalgamated.hpp"
#include "util/HandedModels.h"
#include "support/HandedModelFixture.h"
#include "catch2/trompeloeil.hpp"
// clang-format on

#include <future>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "flow/alarm/TaskAlarm.h"
#include "mock/MockAlarmRecordService.h"
#include "mock/MockAppInfoService.h"
#include "mock/MockCameraService.h"
#include "mock/MockConfigReadService.h"
#include "mock/MockModelService.h"
#include "service/ai/IVisualDecisionService.h"
#include "service/ai/IVisualQuestionService.h"
#include "service/ai/impl/VisualDecisionProtocol.h"
#include "service/event/IEventNotifier.h"
#include "support/MockDefaults.h"
#include "support/ScopedServiceOverride.h"

namespace {

struct TaskAlarmDependencies {
    anet::vision::test::MockAlarmRecordService alarmRecordSvc;
    anet::vision::test::MockCameraService cameraSvc;
    anet::vision::test::MockConfigReadService configReadSvc;
    anet::vision::test::MockAppInfoService appInfoSvc;
    anet::vision::test::NamedExpectations expectations;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IAlarmRecordService> alarmRecord{alarmRecordSvc};
    anet::vision::test::ScopedServiceOverride<anet::vision::service::ICameraChannelQuery> cameraQuery{cameraSvc};
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IConfigReadService> configRead{configReadSvc};
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IOverviewConfig> overviewConfig{appInfoSvc};

    TaskAlarmDependencies() {
        anet::vision::test::AllowOverviewDisabled(appInfoSvc, expectations);
    }
};

class CapturingEventNotifier final : public anet::vision::service::IEventNotifier {
public:
    bool InitializeWebSocket(const std::string&, int) override {
        return true;
    }
    void ShutdownWebSocket() override {}
    void WebSocketEventPush(anet::vision::CMsgOnEventsReq& eventData) override {
        websocketEvents.push_back(eventData);
    }
    bool NotifyComplete(anet::vision::CMsgOnCompleteReq&, anet::vision::CMsgOnCompleteRsp&) override {
        return false;
    }
    bool NotifyInfo(anet::vision::CMsgOnInfoReq&, anet::vision::CMsgonInfoRsp&) override {
        return false;
    }
    bool GetVideoPlayUrl(anet::vision::CMsgGetVideoPlayReq&, anet::vision::CMsgGetVideoPlayRsp&) override {
        return false;
    }
    void SetEventPostQue(anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>&) override {}
    void ClearEventPostQue(const anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>&) override {}
    void SetCollectPostQue(anet::vision::AsyncQueue<anet::vision::CMsgCollectRptReq>&) override {}
    void SetFaceEventPostQue(anet::vision::AsyncQueue<anet::vision::CMsgFaceEventReq>&) override {}
    void EventPush(anet::vision::CMsgOnEventsReq& msg) override {
        httpEvents.push_back(msg);
    }
    void FaceEventPush(anet::vision::CMsgFaceEventReq&) override {}
    void CollectPush(anet::vision::CMsgCollectRptReq&) override {}

    std::vector<anet::vision::CMsgOnEventsReq> websocketEvents;
    std::vector<anet::vision::CMsgOnEventsReq> httpEvents;
};

anet::vision::DataAlarmUnit MakeTaskAlarmUnit(int trackId, std::string trackIdText, anet::vision::util::Box box) {
    anet::vision::DataAlarmUnit unit;
    unit.flowActionId = "area-flow";
    unit.areaId       = "area-1";
    unit.areaName     = "Area 1";
    unit.trackId      = trackId;
    unit.strTrackId   = trackIdText;
    unit.box          = box;
    unit.boxs.push_back(box);

    anet::vision::CMsgOnEventsTarget target;
    target.label      = "no-helmet";
    target.confidence = 0.9F;
    target.trackId    = std::move(trackIdText);
    target.box.x      = box.x;
    target.box.y      = box.y;
    target.box.width  = box.width;
    target.box.height = box.height;
    unit.targets.push_back(std::move(target));
    return unit;
}

anet::vision::AlgDataPtr MakeTaskAlarmFrame() {
    auto data                                  = std::make_shared<anet::vision::AlgData>();
    data->taskDataAlarm.alarmData              = std::make_shared<anet::vision::DataAlarm>();
    data->taskDataAlarm.alarmData->multiAlarms = 1;
    data->taskDataAlarm.alarmData->alarms.push_back(MakeTaskAlarmUnit(9, "track-9", {300, 80, 60, 160}));
    data->taskDataAlarm.alarmData->alarms.push_back(MakeTaskAlarmUnit(4, "track-4", {100, 60, 80, 180}));
    return data;
}

anet::vision::AlgDataPtr MakeUntrackedTaskAlarmFrame() {
    auto data                                  = std::make_shared<anet::vision::AlgData>();
    data->taskDataAlarm.alarmData              = std::make_shared<anet::vision::DataAlarm>();
    data->taskDataAlarm.alarmData->multiAlarms = 1;
    data->taskDataAlarm.alarmData->alarms.push_back(MakeTaskAlarmUnit(-1, "", {100, 60, 80, 180}));
    data->taskDataAlarm.alarmData->alarms.push_back(MakeTaskAlarmUnit(-1, "", {300, 80, 60, 160}));
    data->taskDataAlarm.alarmData->alarms.push_back(MakeTaskAlarmUnit(-1, "", {500, 100, 70, 150}));
    return data;
}

}  // namespace

TEST_CASE("Typed visual ROI records follow the actual merged alarm record and dispatch",
          "[visual-flow][alarm]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    std::string stored;
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_))
        .LR_SIDE_EFFECT(stored = _1.property)
        .RETURN(true);
    anet::vision::ActionNode action;
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto frame = MakeTaskAlarmFrame();
    auto run   = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "epoch", "revision");
    for (auto& unit : frame->taskDataAlarm.alarmData->alarms) {
        unit.bLlmPrejudged = true;
        unit.visualRun     = run;
        unit.visualJudgments.push_back(
            {{"roi_id", unit.strTrackId},
             {"items", nlohmann::json::array({{{"status", "completed"}, {"top1", "false"}},
                                              {{"status", "unknown"}, {"reason", "deadline_exceeded"}}})}});
    }
    alarm.HandFrame(frame);
    REQUIRE(notifier.httpEvents.size() == 1);
    const auto& event = notifier.httpEvents.front();
    REQUIRE(event.bHaveProperty);
    REQUIRE(event.property.visualJudgments.size() == 2);
    CHECK(event.property.visualJudgments[0]["roi_id"] == "track-4");
    CHECK(event.property.visualJudgments[1]["roi_id"] == "track-9");
    auto record = nlohmann::json::parse(stored);
    CHECK(record["visualJudgments"] == event.property.visualJudgments);
    auto reloaded = nlohmann::json(event).get<anet::vision::CMsgOnEventsReq>();
    CHECK(reloaded.property.visualJudgments == event.property.visualJudgments);
}

TEST_CASE("Video VLM answers survive alarm merge, storage and event serialization", "[qwen][alarm]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    std::string stored;
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_))
        .LR_SIDE_EFFECT(stored = _1.property)
        .RETURN(true);
    anet::vision::ActionNode action;
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto frame = MakeTaskAlarmFrame();
    for (auto& unit : frame->taskDataAlarm.alarmData->alarms) {
        unit.bLlmPrejudged = true;
        anet::vision::VlmResult answer;
        answer.nodeId     = "vlm";
        answer.targetId   = unit.strTrackId;
        answer.modelCode  = "3612265";
        answer.question   = "Is a person visible?";
        answer.answer     = "yes";
        answer.decision   = "matched";
        answer.durationMs = 42.5;
        answer.batchSize  = 2;
        answer.frameIndex = "123";
        answer.timestamp  = "456789";
        unit.vlmResults.push_back(answer);
    }
    alarm.HandFrame(frame);
    REQUIRE(notifier.httpEvents.size() == 1);
    const auto& event = notifier.httpEvents.front();
    REQUIRE(event.bHaveProperty);
    REQUIRE(event.property.vlmResults.size() == 2);
    CHECK(event.property.vlmResults[0].targetId == "track-4");
    CHECK(event.property.vlmResults[1].targetId == "track-9");
    const auto expected = nlohmann::json(event.property.vlmResults);
    CHECK(nlohmann::json::parse(stored)["vlmResults"] == expected);
    const auto reloaded = nlohmann::json(event).get<anet::vision::CMsgOnEventsReq>();
    CHECK(nlohmann::json(reloaded.property.vlmResults) == expected);
}

TEST_CASE("An alarm names its workflow's handed models and its confidence", "[alarm][decision]") {
    std::vector<anet::vision::util::HandedModel> handed;
    for (const auto* code : {"7982161", "9275710"}) {
        auto model           = anet::vision::test::MakeHandedModel(code, anet::vision::test::HandedConfig(code));
        model.algorithm_code = code;
        handed.push_back(std::move(model));
    }
    anet::vision::util::HandedModels::Install(std::make_shared<const anet::vision::util::HandedModels>(std::move(handed)));
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto algorithm           = std::make_shared<anet::vision::ActionAlg>();
    algorithm->algorithmCode = "15";
    for (const auto* code : {"7982161", "", "9275710", "7982161"}) {
        anet::vision::ActionNode node;
        node.atomicCode = code;
        algorithm->workFlow.push_back(node);
    }
    alarm.SetActionAlg(algorithm);
    auto frame                                                       = MakeTaskAlarmFrame();
    frame->taskDataAlarm.alarmData->alarms[1].targets[0].confidence = 0.95F;
    alarm.HandFrame(frame);
    anet::vision::util::HandedModels::Install(
        std::make_shared<const anet::vision::util::HandedModels>(std::vector<anet::vision::util::HandedModel>{}));
    REQUIRE(notifier.httpEvents.size() == 1);
    const auto decision = nlohmann::json(notifier.httpEvents.front())["decision"];
    REQUIRE(decision["models"].size() == 2);
    CHECK(decision["models"][0] ==
          nlohmann::json{{"code", "7982161"}, {"digest", std::string(64, '1')}, {"version", 3}});
    CHECK(decision["models"][1]["code"] == "9275710");
    CHECK(decision["confidence"].get<float>() == 0.95F);
}

TEST_CASE("Stopped visual runs cannot publish queued alarm units", "[visual-flow][alarm]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    FORBID_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_));
    anet::vision::ActionNode action;
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto frame = MakeTaskAlarmFrame();
    auto run   = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "epoch", "revision");
    for (auto& unit : frame->taskDataAlarm.alarmData->alarms) {
        unit.bLlmPrejudged = true;
        unit.visualRun     = run;
    }
    run->Invalidate();
    alarm.HandFrame(frame);
    CHECK(notifier.httpEvents.empty());
    CHECK(alarm.GetAlarmRealCnt() == 0);
}

TEST_CASE("Visual invalidation during event construction does not consume suppression or alarm budgets",
          "[visual-flow][alarm][epoch]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    auto oldRun = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "old", "revision");
    int builds  = 0;
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel"))
        .TIMES(2)
        .LR_SIDE_EFFECT(if (++builds == 1) oldRun->Invalidate())
        .RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);
    std::vector<anet::vision::MsgDynamicKeyValue> params;
    for (const auto& [key, value] :
         std::vector<std::pair<std::string, std::string>>{{"targetAlarmCount", "1"},
                                                          {"alarmInterval", "300"},
                                                          {"targetAlarmInterval", "300"},
                                                          {"restrainSwitch", "1"},
                                                          {"overlapRate", "0.5"},
                                                          {"restrainTime", "1"}}) {
        anet::vision::MsgDynamicKeyValue p;
        p.key   = "param." + key;
        p.keys  = {"param", key};
        p.value = value;
        params.push_back(p);
    }
    // Configuration is applied to the exact task; verify publication behavior below.
    alarm.SetParam("channel", "task", params);
    auto send = [&](std::shared_ptr<anet::vision::service::VisualDecisionRun> run) {
        auto frame = MakeTaskAlarmFrame();
        frame->taskDataAlarm.alarmData->alarms.resize(1);
        auto& unit         = frame->taskDataAlarm.alarmData->alarms.front();
        unit.bLlmPrejudged = true;
        unit.visualRun     = std::move(run);
        alarm.HandFrame(frame);
    };
    send(oldRun);
    REQUIRE(alarm.GetAlarmRealCnt() == 0);
    REQUIRE(notifier.httpEvents.empty());
    send(std::make_shared<anet::vision::service::VisualDecisionRun>("task", "new", "revision-2"));
    CHECK(alarm.GetAlarmRealCnt() == 1);
    CHECK(notifier.httpEvents.size() == 1);
}

TEST_CASE("TaskAlarm emits one event with all same-frame abnormal targets", "[alarm][batch][event]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> notifierRegistration(notifier);

    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);

    anet::vision::ActionNode action;
    action.actionId     = "alarm-action";
    action.actionName   = "Alarm";
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);

    anet::vision::MsgDynamicKeyValue targetCount;
    targetCount.key   = "param.targetAlarmCount";
    targetCount.value = "1";
    targetCount.keys  = {"param", "targetAlarmCount"};
    std::vector<anet::vision::MsgDynamicKeyValue> params{targetCount};
    alarm.SetParam("channel", "task", params);

    alarm.HandFrame(MakeTaskAlarmFrame());

    REQUIRE(alarm.GetAlarmRealCnt() == 1);
    REQUIRE(notifier.httpEvents.size() == 1);
    REQUIRE(notifier.websocketEvents.size() == 1);
    REQUIRE(notifier.httpEvents[0].targets.size() == 2);
    CHECK(notifier.httpEvents[0].recordId == "track-4");
    CHECK(notifier.httpEvents[0].targets[0].trackId == "track-4");
    CHECK(notifier.httpEvents[0].targets[1].trackId == "track-9");

    // Both target counters must be updated by the first batch. With a per-target
    // limit of one, the next frame must not leak a second event for either target.
    alarm.HandFrame(MakeTaskAlarmFrame());
    CHECK(alarm.GetAlarmRealCnt() == 1);
    CHECK(notifier.httpEvents.size() == 1);
    CHECK(notifier.websocketEvents.size() == 1);
}

TEST_CASE("TaskAlarm emits one event for any number of untracked same-frame targets",
          "[alarm][batch][event][untracked]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> notifierRegistration(notifier);

    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);

    anet::vision::ActionNode action;
    action.actionId     = "alarm-action";
    action.actionName   = "Alarm";
    action.flowActionId = "alarm-flow";
    anet::vision::TaskAlarm alarm("channel", "task", action);

    alarm.HandFrame(MakeUntrackedTaskAlarmFrame());

    REQUIRE(alarm.GetAlarmRealCnt() == 1);
    REQUIRE(notifier.httpEvents.size() == 1);
    REQUIRE(notifier.websocketEvents.size() == 1);
    REQUIRE(notifier.httpEvents[0].targets.size() == 3);
    CHECK(notifier.httpEvents[0].recordId.empty());
    CHECK(notifier.httpEvents[0].targets[0].box.x == 100);
    CHECK(notifier.httpEvents[0].targets[1].box.x == 300);
    CHECK(notifier.httpEvents[0].targets[2].box.x == 500);
}

TEST_CASE("Associated alarm flows preserve every visual audit and configuration fence",
          "[visual-flow][alarm][association]") {
    const bool untrackedPrimary = GENERATE(false, true);
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    std::string stored;
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_))
        .LR_SIDE_EFFECT(stored = _1.property)
        .RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto frame       = MakeTaskAlarmFrame();
    auto& data       = *frame->taskDataAlarm.alarmData;
    data.multiAlarms = 2;
    for (size_t i = 0; i < data.alarms.size(); ++i) {
        auto& unit         = data.alarms[i];
        unit.flowActionId  = "flow-" + std::to_string(i);
        unit.bLlmPrejudged = true;
        unit.visualRun =
            std::make_shared<anet::vision::service::VisualDecisionRun>("task", unit.flowActionId, "revision");
        unit.visualJudgments.push_back({{"roi_id", unit.strTrackId}, {"flow_action_id", unit.flowActionId}});
    }
    if (untrackedPrimary)
        data.alarms.front().trackId = -1;
    alarm.HandFrame(frame);
    REQUIRE(notifier.httpEvents.size() == 1);
    REQUIRE(notifier.httpEvents.front().property.visualJudgments.size() == 2);
    std::set<std::string> flows;
    for (const auto& record : notifier.httpEvents.front().property.visualJudgments)
        flows.insert(record.at("flow_action_id"));
    CHECK(flows == std::set<std::string>{"flow-0", "flow-1"});
    CHECK(nlohmann::json::parse(stored)["visualJudgments"] ==
          notifier.httpEvents.front().property.visualJudgments);
}

TEST_CASE("Invalidating either associated visual flow cancels publication without consuming target budgets",
          "[visual-flow][alarm][association][epoch]") {
    const int cancelled = GENERATE(0, 1);
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    auto first        = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "first", "revision");
    auto second       = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "second", "revision");
    auto cancelledRun = cancelled == 0 ? first : second;
    int builds        = 0;
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel"))
        .TIMES(2)
        .LR_SIDE_EFFECT(if (++builds == 1) cancelledRun->Invalidate())
        .RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    anet::vision::MsgDynamicKeyValue limit;
    limit.key   = "param.targetAlarmCount";
    limit.keys  = {"param", "targetAlarmCount"};
    limit.value = "1";
    std::vector<anet::vision::MsgDynamicKeyValue> parameters{limit};
    alarm.SetParam("channel", "task", parameters);
    auto send = [&] {
        auto frame                  = MakeTaskAlarmFrame();
        auto& data                  = *frame->taskDataAlarm.alarmData;
        data.multiAlarms            = 2;
        data.alarms[0].flowActionId = "first";
        data.alarms[1].flowActionId = "second";
        data.alarms[0].visualRun    = first;
        data.alarms[1].visualRun    = second;
        for (auto& unit : data.alarms) {
            unit.bLlmPrejudged = true;
            unit.visualJudgments.push_back({{"roi_id", unit.strTrackId}});
        }
        alarm.HandFrame(frame);
    };
    send();
    CHECK(notifier.httpEvents.empty());
    CHECK(alarm.GetAlarmRealCnt() == 0);
    first  = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "fresh-first", "revision");
    second = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "fresh-second", "revision");
    send();
    CHECK(notifier.httpEvents.size() == 1);
    CHECK(alarm.GetAlarmRealCnt() == 1);
}

TEST_CASE("A stopped secondary visual contributor prevents an otherwise unguarded alarm publication",
          "[visual-flow][alarm][association]") {
    TaskAlarmDependencies mocks;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    FORBID_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_));
    FORBID_CALL(mocks.cameraSvc, GetChannelName(trompeloeil::_));
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto frame                                             = MakeTaskAlarmFrame();
    frame->taskDataAlarm.alarmData->multiAlarms            = 2;
    frame->taskDataAlarm.alarmData->alarms[0].flowActionId = "first";
    auto& second                                           = frame->taskDataAlarm.alarmData->alarms[1];
    second.flowActionId                                    = "second";
    second.visualRun = std::make_shared<anet::vision::service::VisualDecisionRun>("task", "stopped", "revision");
    second.visualRun->Invalidate();
    alarm.HandFrame(frame);
    CHECK(notifier.httpEvents.empty());
    CHECK(alarm.GetAlarmRealCnt() == 0);
}

namespace {
using VisualJson = nlohmann::json;
class AlarmQuestions final : public anet::vision::service::IVisualQuestionService {
public:
    int calls{0};
    std::vector<anet::vision::service::VisualQuestionSpec> latest;
    std::shared_ptr<anet::vision::service::VisualDecisionRun> run;
    std::shared_future<anet::vision::service::VisualQuestionPreparation> Prepare(
        std::vector<anet::vision::service::VisualQuestionSpec> questions,
        std::shared_ptr<anet::vision::service::VisualDecisionRun> value, std::chrono::milliseconds) override {
        ++calls;
        latest = questions;
        run    = std::move(value);
        anet::vision::service::VisualQuestionPreparation result;
        result.ready          = true;
        result.manifestSha256 = std::string(64, 'a');
        for (const auto& q : questions)
            result.questions.push_back({q.itemId,
                                        q.question.at("id"),
                                        q.question.at("version"),
                                        std::string(64, 'b'),
                                        2,
                                        {"false", "true"},
                                        {{"value", 1.0}, {"bucket", "test"}, {"source", "test"}}});
        std::promise<anet::vision::service::VisualQuestionPreparation> promise;
        promise.set_value(result);
        return promise.get_future().share();
    }
};
class AlarmDecisions final : public anet::vision::service::IVisualDecisionService {
public:
    int calls{0};
    std::function<void()> onDecide;
    std::vector<anet::vision::service::VisualDecisionRequest> requests;
    bool Available() const override {
        return true;
    }
    VisualJson Counters() const override {
        return {};
    }
    anet::vision::service::VisualDecisionResult Decide(const anet::vision::service::VisualDecisionRequest& request,
                                                std::shared_ptr<anet::vision::service::VisualDecisionRun> run,
                                                Prepare prepare, std::chrono::milliseconds) override {
        ++calls;
        requests.push_back(request);
        prepare();  // Verify the entrypoint invokes preparation, even for an absent test frame.
        if (onDecide)
            onDecide();
        VisualJson identity{{"request_id", "request-" + std::to_string(calls)},
                            {"task_id", run->taskId},
                            {"run_epoch", run->runEpoch},
                            {"config_revision", run->configRevision},
                            {"frame_id", request.frameId},
                            {"roi_id", request.roiId},
                            {"manifest_sha256", std::string(64, 'a')},
                            {"items", VisualJson::array()}};
        for (const auto& q : request.questions)
            identity["items"].push_back(anet::vision::service::visual::ItemIdentity(q));
        auto response = anet::vision::service::visual::Failure(identity, "mock_numeric_result");
        // This is structural review-only coverage: even a mocked false model
        // decision must remain an alarm until that scenario is qualified.
        response["status"] = "completed";
        for (auto& item : response["items"]) {
            item["status"] = "completed";
            item["top1"]   = "false";
        }
        return {identity, response};
    }
};
anet::vision::MsgDynamicKeyValue AlarmParameter(const std::string& key, const std::string& value) {
    anet::vision::MsgDynamicKeyValue p;
    p.key   = "param." + key;
    p.keys  = {"param", key};
    p.value = value;
    return p;
}
std::vector<anet::vision::MsgDynamicKeyValue> TypedAlarmParameters() {
    return {AlarmParameter("enableLlmReview", "1"), AlarmParameter("llmProvider", "laya_v"),
            AlarmParameter("llmReviewContent", "an alarm target")};
}
struct AlarmVisualDependencies {
    AlarmQuestions questions;
    AlarmDecisions decisions;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IVisualQuestionService> q{questions};
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IVisualDecisionService> d{decisions};
};
}  // namespace

TEST_CASE("Generic Laya alarm review preserves every target and binds decisions to the real event",
          "[visual-flow][alarm-generic]") {
    const bool oneUnit      = GENERATE(false, true);
    const bool storeSuccess = GENERATE(false, true);
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    std::string stored;
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_))
        .LR_SIDE_EFFECT(stored = _1.property)
        .RETURN(storeSuccess);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto parameters = TypedAlarmParameters();
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    const int prepared = visual.questions.calls;
    auto frame         = MakeTaskAlarmFrame();
    if (oneUnit) {
        auto& units = frame->taskDataAlarm.alarmData->alarms;
        units[0].targets.insert(units[0].targets.end(), units[1].targets.begin(), units[1].targets.end());
        units[0].boxs.insert(units[0].boxs.end(), units[1].boxs.begin(), units[1].boxs.end());
        units.resize(1);
    }
    alarm.HandFrame(frame);
    REQUIRE(visual.decisions.calls == 2);
    CHECK(visual.questions.calls == prepared);
    REQUIRE(notifier.httpEvents.size() == 1);
    const auto& event = notifier.httpEvents.front();
    REQUIRE(event.property.visualJudgments.size() == 2);
    CHECK(event.targets.size() == 2);
    std::set<std::string> rois;
    for (const auto& record : event.property.visualJudgments) {
        CHECK(record["event_id"] == event.messageId);
        CHECK(record["entrypoint"] == "alarm_review");
        CHECK(record["alarm_filter_applied"] == false);
        CHECK(record.contains("advice_retain"));
        CHECK(record["audit"]["alarm_record"] == (storeSuccess ? "stored" : "failed"));
        CHECK(record["roi"]["reason"] == "invalid_source_frame");
        REQUIRE(record["result"]["status"] == "completed");
        CHECK(record["result"]["items"][0]["top1"] == "false");
        rois.insert(record["request"]["roi_id"]);
    }
    CHECK(rois.size() == 2);
    if (storeSuccess)
        CHECK(nlohmann::json::parse(stored)["visualJudgments"] == event.property.visualJudgments);
}

TEST_CASE(
    "Generic alarm question selection is task-scoped and explicit ROI questions override custom content",
    "[visual-flow][alarm-generic][config]") {
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto parameters = TypedAlarmParameters();
    parameters.push_back(
        AlarmParameter("visual.question.region",
                       R"({"id":"region","version":1,"type":"noul","instructions":"area specific"})"));
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    auto original = visual.questions.run;
    CHECK_FALSE(alarm.SetParam("other-channel", "task", parameters));
    CHECK_FALSE(alarm.ModifyParam("channel", "other-task", parameters));
    CHECK(original->Active());
    anet::vision::MsgTaskArea area;
    area.areaId = "area-1";
    anet::vision::MsgDynamicKeyValue select;
    select.key   = "visual.questions";
    select.value = "[\"region\"]";
    area.params.push_back(select);
    std::vector<anet::vision::MsgTaskArea> areas{area}, shields;
    REQUIRE(alarm.SetArea("channel", "task", areas, shields));
    CHECK_FALSE(original->Active());
    alarm.HandFrame(MakeTaskAlarmFrame());
    REQUIRE(visual.decisions.requests.size() == 2);
    for (const auto& request : visual.decisions.requests) {
        REQUIRE(request.questions.size() == 1);
        CHECK(request.questions.front().questionId == "region");
    }
    auto beforeStop = visual.questions.run;
    alarm.Stop();
    CHECK_FALSE(beforeStop->Active());
    alarm.HandFrame(MakeTaskAlarmFrame());
    CHECK(visual.decisions.calls == 2);
}

TEST_CASE("Generic alarm capture precedes association so each original area and target survives",
          "[visual-flow][alarm-generic][association]") {
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto parameters = TypedAlarmParameters();
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    auto frame                  = MakeTaskAlarmFrame();
    auto& data                  = *frame->taskDataAlarm.alarmData;
    data.multiAlarms            = 2;
    data.alarms[0].flowActionId = "flow-0";
    data.alarms[1].flowActionId = "flow-1";
    alarm.HandFrame(frame);
    REQUIRE(notifier.httpEvents.size() == 1);
    const auto& records = notifier.httpEvents[0].property.visualJudgments;
    REQUIRE(records.size() == 2);
    CHECK(records[0]["flow_action_id"] == "flow-0");
    CHECK(records[0]["alarm_box"] == nlohmann::json::array({300, 80, 60, 160}));
    CHECK(records[1]["flow_action_id"] == "flow-1");
    CHECK(records[1]["alarm_box"] == nlohmann::json::array({100, 60, 80, 180}));
}

TEST_CASE("Generic review does not re-review pre-judged or suppressed targets",
          "[visual-flow][alarm-generic]") {
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).TIMES(2).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).TIMES(2).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).TIMES(2).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto parameters = TypedAlarmParameters();
    parameters.push_back(AlarmParameter("targetAlarmCount", "1"));
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    auto frame                                              = MakeTaskAlarmFrame();
    frame->taskDataAlarm.alarmData->alarms[0].bLlmPrejudged = true;
    alarm.HandFrame(frame);
    CHECK(visual.decisions.calls == 1);
    REQUIRE(notifier.httpEvents.size() == 2);
    alarm.HandFrame(MakeTaskAlarmFrame());
    CHECK(visual.decisions.calls == 1);
}

TEST_CASE("Generic alarm compilation reads semantic model names and handles non-helmet scenarios",
          "[visual-flow][alarm-generic][catalog]") {
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    anet::vision::test::MockModelService models;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IModelQuery> modelRegistration(models);
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ModelInfo model;
    model.labels = {{"smoke", "smoke", "0"}, {"fire", "fire", "1"}};
    REQUIRE_CALL(models, GetModelInfo("upstream-model")).RETURN(model);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto algorithm           = std::make_shared<anet::vision::ActionAlg>();
    algorithm->algorithmCode = "fire-scene";
    algorithm->algorithmName = "fire detection";
    anet::vision::ActionNode detector;
    detector.atomicCode = "upstream-model";
    algorithm->workFlow.push_back(detector);
    alarm.SetActionAlg(algorithm);
    auto parameters = TypedAlarmParameters();
    parameters.pop_back();
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    REQUIRE(visual.questions.latest.size() == 3);
    auto frame                                           = MakeTaskAlarmFrame();
    frame->taskDataAlarm.alarmData->alarms[0].confidence = {{"smoke", "upstream-model", 0.9F}};
    frame->taskDataAlarm.alarmData->alarms[1].attrRsts   = {{"hazard", "fire", "upstream-model", 0.8F}};
    alarm.HandFrame(frame);
    REQUIRE(visual.decisions.requests.size() == 2);
    CHECK(visual.decisions.requests[0].questions[0].questionId !=
          visual.decisions.requests[1].questions[0].questionId);
    REQUIRE(notifier.httpEvents.size() == 1);
    CHECK(notifier.httpEvents[0].algorithmCode == "fire-scene");
    const auto& records = notifier.httpEvents[0].property.visualJudgments;
    REQUIRE(records.size() == 2);
    CHECK(records[0]["subject_source"] == "attribute_label");
    CHECK(records[1]["subject_source"] == "confidence_label");
}

TEST_CASE(
    "Editing generic review during inference cancels stale publication and leaves the next alarm available",
    "[visual-flow][alarm-generic][epoch]") {
    using namespace std::chrono_literals;
    TaskAlarmDependencies mocks;
    AlarmVisualDependencies visual;
    CapturingEventNotifier notifier;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IEventNotifier> registration(notifier);
    REQUIRE_CALL(mocks.cameraSvc, GetChannelName("channel")).TIMES(2).RETURN("Camera");
    REQUIRE_CALL(mocks.configReadSvc, IsNetworkModel()).RETURN(true);
    REQUIRE_CALL(mocks.alarmRecordSvc, Insert(trompeloeil::_)).RETURN(true);
    anet::vision::ActionNode action;
    anet::vision::TaskAlarm alarm("channel", "task", action);
    auto parameters = TypedAlarmParameters();
    parameters.push_back(AlarmParameter("targetAlarmCount", "1"));
    REQUIRE(alarm.SetParam("channel", "task", parameters));
    auto old = visual.questions.run;
    std::promise<void> entered;
    visual.decisions.onDecide = [&] {
        if (visual.decisions.calls == 1) {
            entered.set_value();
            const auto deadline = std::chrono::steady_clock::now() + 2s;
            while (old->Active() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(1ms);
        }
    };
    auto inference   = std::async(std::launch::async, [&] { alarm.HandFrame(MakeTaskAlarmFrame()); });
    const auto ready = entered.get_future().wait_for(2s);
    REQUIRE(ready == std::future_status::ready);
    std::vector<anet::vision::MsgDynamicKeyValue> edited{AlarmParameter("llmReviewContent", "new question")};
    CHECK(alarm.ModifyParam("channel", "task", edited));
    inference.get();
    CHECK_FALSE(old->Active());
    CHECK(notifier.httpEvents.empty());
    CHECK(alarm.GetAlarmRealCnt() == 0);
    alarm.HandFrame(MakeTaskAlarmFrame());
    REQUIRE(notifier.httpEvents.size() == 1);
    CHECK(alarm.GetAlarmRealCnt() == 1);
    const auto& records = notifier.httpEvents.front().property.visualJudgments;
    REQUIRE(records.size() == 2);
    for (const auto& record : records)
        CHECK(record["request"]["config_revision"] != old->configRevision);
}
