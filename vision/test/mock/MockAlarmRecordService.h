#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/event/IAlarmRecordService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockAlarmRecordService : public anet::vision::service::IAlarmRecordService {
public:
    MAKE_MOCK2(QueryEvents, std::vector<anet::vision::MsgEventUnit>(anet::vision::MsgConditionEvent&, int64_t&), override);
    MAKE_MOCK2(QueryAlarmRecords,
               anet::vision::service::AlarmQueryResult(const anet::vision::service::AlarmQueryCondition&, int), override);
    MAKE_MOCK1(QueryPassengerFlow, anet::vision::service::FlowQueryResult(const anet::vision::service::FlowQueryCondition&),
               override);
    MAKE_MOCK2(UpdateAlarmReportStatus, bool(const std::string&, bool), override);
    MAKE_MOCK1(Insert, bool(anet::vision::AlarmRecordUnit&), override);
    MAKE_MOCK1(InsertFace, bool(anet::vision::AlarmRecordUnit&), override);
    MAKE_MOCK2(QueryFace, std::vector<anet::vision::MsgEventUnit>(anet::vision::MsgConditionEvent&, int64_t&), override);
    MAKE_MOCK1(RemoveItems, void(const std::vector<std::string>&), override);
    MAKE_MOCK1(DeleteEvents, anet::vision::service::AlarmDeleteResult(const std::vector<std::string>&), override);
    MAKE_MOCK5(InsertPassFlow, bool(const std::string&, const std::string&, uint64_t, int, int), override);
};

}  // namespace anet::vision::test
