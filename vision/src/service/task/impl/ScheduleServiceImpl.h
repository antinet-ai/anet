// ScheduleService implementation - time template configuration management

#pragma once

#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "service/task/IScheduleService.h"
#include "service/task/dto/ScheduleMsgTypes.h"

namespace anet::vision::service {

class ScheduleServiceImpl : public IScheduleService {
public:
    ScheduleServiceImpl();
    anet::vision::util::ErrorEnum PutManaged(const anet::vision::MsgScheduleTemplate& config) override;

    anet::vision::util::ErrorEnum Add(anet::vision::MsgScheduleTemplate& config, std::string& id) override;
    anet::vision::util::ErrorEnum Update(anet::vision::MsgScheduleTemplate& config) override;
    anet::vision::util::ErrorEnum Delete(const std::string& scheduleId) override;
    std::vector<anet::vision::MsgScheduleTemplate> Query(const std::string& groupId, int pageNum, int pageSize,
                                                  size_t& total) override;

    bool Exist(const std::string& scheduleId, std::string& scheduleName) override;
    bool Exist(const std::string& scheduleId) override;
    bool InRunTime(const std::string& scheduleId) override;
    std::string GetDefaultId() override;

private:
    /// Build a default schedule template covering the specified weekdays (0=Sun..6=Sat).
    static anet::vision::MsgScheduleTemplate MakeDefaultSchedule(const std::string& name, const std::string& id,
                                                          int weekday_begin, int weekday_end);

    bool InRunTime(anet::vision::MsgScheduleTemplate& schedule);
    bool InRunTime(const std::string& scheduleId, std::vector<anet::vision::MsgScheduleTemplate>& configs);
    void SetDefault();
    bool ScheduleInDefault(const std::string& scheduleId) const;
    bool ExistDefault(const std::string& scheduleId, std::string& scheduleName) const;

    static constexpr const char* kConfFileName = "scheduleTemplate.json";
    static constexpr size_t kMaxScheduleCount  = 100;

    std::shared_mutex mtx_;
    std::vector<anet::vision::MsgScheduleTemplate> config_;
    std::vector<anet::vision::MsgScheduleTemplate> config_default_;
};

}  // namespace anet::vision::service
