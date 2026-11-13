// Alarm record service — manages task event, face event, and
// passenger flow records in the local SQLite database.
//
// Alarm inserts use a serialized write connection so shared-connection readers
// cannot leave them on a stale WAL snapshot after an audit writer commits.

#pragma once

#include <memory>

#include "db/FaceTaskEventDao.h"
#include "db/PassengerFlowDao.h"
#include "db/TaskEventDao.h"
#include "service/event/IAlarmRecordService.h"

namespace anet::vision::service {

class AlarmRecordServiceImpl : public IAlarmRecordService {
public:
    AlarmRecordServiceImpl();
    ~AlarmRecordServiceImpl() override;

    std::vector<anet::vision::MsgEventUnit> QueryEvents(anet::vision::MsgConditionEvent& condition,
                                                 int64_t& total) override;

    AlarmQueryResult QueryAlarmRecords(const AlarmQueryCondition& condition, int order) override;

    FlowQueryResult QueryPassengerFlow(const FlowQueryCondition& condition) override;

    bool UpdateAlarmReportStatus(const std::string& record_id, bool reported) override;

    bool Insert(anet::vision::AlarmRecordUnit& unit) override;

    bool InsertFace(anet::vision::AlarmRecordUnit& unit) override;

    std::vector<anet::vision::MsgEventUnit> QueryFace(anet::vision::MsgConditionEvent& condition, int64_t& total) override;

    void RemoveItems(const std::vector<std::string>& list) override;

    AlarmDeleteResult DeleteEvents(const std::vector<std::string>& ids) override;

    bool InsertPassFlow(const std::string& camera_id, const std::string& algorithm_id, uint64_t hour,
                        int enter_num, int leave_num) override;

private:
    anet::vision::db::TaskEventData AlarmDataToEventData(anet::vision::AlarmRecordUnit& unit);

    anet::vision::db::FaceTaskEventData AlarmDataToFaceEventData(anet::vision::AlarmRecordUnit& unit);

    std::shared_ptr<SQLite::Database> event_write_database_;
    std::shared_ptr<anet::vision::db::TaskEventDao> db_event_writer_;
    std::shared_ptr<anet::vision::db::TaskEventDao> db_event_{nullptr};
    std::shared_ptr<anet::vision::db::PassengerFlowDao> db_pass_flow_event_{nullptr};
    std::shared_ptr<anet::vision::db::FaceTaskEventDao> db_face_event_{nullptr};
};

}  // namespace anet::vision::service
