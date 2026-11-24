// ScheduleServiceImpl — ScheduleService implementation - time template configuration management

#include "service/task/impl/ScheduleServiceImpl.h"

#include <algorithm>
#include <filesystem>

#include "util/DateTimeFormat.h"
#include "util/JsonStructUtil.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/TimeUtil.h"
#include "util/UuidUtil.h"

namespace anet::vision::service {

// ── Helper ──────────────────────────────────────────────────────────────────

anet::vision::MsgScheduleTemplate ScheduleServiceImpl::MakeDefaultSchedule(const std::string& name,
                                                                    const std::string& id, int weekday_begin,
                                                                    int weekday_end) {
    anet::vision::MsgScheduleTemplate tpl;
    tpl.is_default   = true;
    tpl.scheduleName = name;
    tpl.scheduleId   = id;
    for (int day = weekday_begin; day < weekday_end; ++day) {
        anet::vision::MsgScheduleConfig cfg;
        cfg.weekDay = day % 7;
        anet::vision::MsgRunTime rt;
        rt.timeBegin = "00:00:00";
        rt.timeEnd   = "23:59:59";
        cfg.runTime.push_back(rt);
        tpl.scheduleConfig.push_back(cfg);
    }
    return tpl;
}

// ── Construction ────────────────────────────────────────────────────────────

ScheduleServiceImpl::ScheduleServiceImpl() {
    SetDefault();
    auto cfg_path = (std::filesystem::path(anet::vision::path::GetCfgPath()) / kConfFileName).string();
    if (!anet::vision::util::LoadStructFromJsonFile(cfg_path, config_)) {
        LOG_WARN("Failed to load schedule config from {}", cfg_path);
    }
    LOG_INFO("{}", "ScheduleServiceImpl Init");
}

void ScheduleServiceImpl::SetDefault() {
    config_default_.push_back(MakeDefaultSchedule("Full Time", "e89c6c6385e5454b35cde0d1653vg", 0, 7));
    config_default_.push_back(MakeDefaultSchedule("Weekday", "e89c6c6385e545e935cde0d1653vw", 1, 6));
    config_default_.push_back(MakeDefaultSchedule("Weekend Work", "ec04a56542d347ef993ebf46a9317", 6, 8));
}

std::string ScheduleServiceImpl::GetDefaultId() {
    return config_default_.front().scheduleId;
}

// ── CRUD ────────────────────────────────────────────────────────────────────

anet::vision::util::ErrorEnum ScheduleServiceImpl::PutManaged(const anet::vision::MsgScheduleTemplate& config) {
    if (config.scheduleId.empty() || config.is_default || ScheduleInDefault(config.scheduleId)) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }
    std::lock_guard<std::shared_mutex> lock(mtx_);
    auto candidate = config_;
    auto it        = std::find_if(candidate.begin(), candidate.end(),
                                  [&](const auto& value) { return value.scheduleId == config.scheduleId; });
    if (it == candidate.end()) {
        if (candidate.size() >= kMaxScheduleCount)
            return anet::vision::util::ErrorEnum::TimeTemplateCountLimit;
        candidate.push_back(config);
    } else {
        *it = config;
    }
    auto path = (std::filesystem::path(anet::vision::path::GetCfgPath()) / kConfFileName).string();
    if (!anet::vision::util::SaveStructToJsonFile(path, candidate))
        return anet::vision::util::ErrorEnum::SysErr;
    config_.swap(candidate);
    return anet::vision::util::ErrorEnum::Success;
}

anet::vision::util::ErrorEnum ScheduleServiceImpl::Add(anet::vision::MsgScheduleTemplate& config, std::string& id) {
    config.scheduleId = anet::vision::util::GenerateUUID();
    id                = config.scheduleId;

    std::lock_guard<std::shared_mutex> lock(mtx_);
    if (config_.size() >= kMaxScheduleCount) {
        return anet::vision::util::ErrorEnum::TimeTemplateCountLimit;
    }
    config_.push_back(config);

    auto path = (std::filesystem::path(anet::vision::path::GetCfgPath()) / kConfFileName).string();
    if (!anet::vision::util::SaveStructToJsonFile(path, config_)) {
        LOG_WARN("Failed to save schedule config to {}", path);
    }
    return anet::vision::util::ErrorEnum::Success;
}

bool ScheduleServiceImpl::ScheduleInDefault(const std::string& scheduleId) const {
    return std::any_of(config_default_.begin(), config_default_.end(),
                       [&](const anet::vision::MsgScheduleTemplate& cfg) { return cfg.scheduleId == scheduleId; });
}

anet::vision::util::ErrorEnum ScheduleServiceImpl::Update(anet::vision::MsgScheduleTemplate& config) {
    std::lock_guard<std::shared_mutex> lock(mtx_);

    if (ScheduleInDefault(config.scheduleId)) {
        return anet::vision::util::ErrorEnum::DefaultCantBeUpdate;
    }
    auto it = std::find_if(config_.begin(), config_.end(), [&](const anet::vision::MsgScheduleTemplate& cfg) {
        return cfg.scheduleId == config.scheduleId;
    });

    if (it == config_.end()) {
        LOG_INFO("{} Not Exist", config.scheduleId);
        return anet::vision::util::ErrorEnum::TimeTemplateNotExist;
    }
    *it = config;
    LOG_INFO("{}/{} Update", config.scheduleId, config.scheduleName);

    auto path = (std::filesystem::path(anet::vision::path::GetCfgPath()) / kConfFileName).string();
    if (!anet::vision::util::SaveStructToJsonFile(path, config_)) {
        LOG_WARN("Failed to save schedule config to {}", path);
    }
    return anet::vision::util::ErrorEnum::Success;
}

anet::vision::util::ErrorEnum ScheduleServiceImpl::Delete(const std::string& scheduleId) {
    std::lock_guard<std::shared_mutex> lock(mtx_);
    if (ScheduleInDefault(scheduleId)) {
        return anet::vision::util::ErrorEnum::DefaultCantBeDelete;
    }
    auto it = std::find_if(config_.begin(), config_.end(), [&](const anet::vision::MsgScheduleTemplate& cfg) {
        return cfg.scheduleId == scheduleId;
    });

    if (it == config_.end()) {
        LOG_INFO("{} Not Exist", scheduleId);
        return anet::vision::util::ErrorEnum::TimeTemplateNotExist;
    }
    LOG_INFO("{}/{} Delete", it->scheduleId, it->scheduleName);
    auto previous = config_;
    config_.erase(it);

    auto path = (std::filesystem::path(anet::vision::path::GetCfgPath()) / kConfFileName).string();
    if (!anet::vision::util::SaveStructToJsonFile(path, config_)) {
        LOG_WARN("Failed to save schedule config to {}", path);
        config_.swap(previous);
        return anet::vision::util::ErrorEnum::SysErr;
    }
    return anet::vision::util::ErrorEnum::Success;
}

// ── Query ───────────────────────────────────────────────────────────────────

bool ScheduleServiceImpl::Exist(const std::string& scheduleId, std::string& schedule_name) {
    if (ExistDefault(scheduleId, schedule_name)) {
        return true;
    }

    std::shared_lock<std::shared_mutex> lock(mtx_);
    auto it = std::find_if(config_.begin(), config_.end(), [&](const anet::vision::MsgScheduleTemplate& cfg) {
        return cfg.scheduleId == scheduleId;
    });

    if (it == config_.end()) {
        return false;
    }
    schedule_name = it->scheduleName;
    return true;
}

bool ScheduleServiceImpl::ExistDefault(const std::string& scheduleId, std::string& schedule_name) const {
    // config_default_ is immutable after construction, no lock needed
    auto it =
        std::find_if(config_default_.begin(), config_default_.end(),
                     [&](const anet::vision::MsgScheduleTemplate& cfg) { return cfg.scheduleId == scheduleId; });

    if (it == config_default_.end()) {
        return false;
    }
    schedule_name = it->scheduleName;
    return true;
}

bool ScheduleServiceImpl::Exist(const std::string& scheduleId) {
    std::string schedule_name;
    if (ExistDefault(scheduleId, schedule_name)) {
        return true;
    }
    return Exist(scheduleId, schedule_name);
}

// ── InRunTime ───────────────────────────────────────────────────────────────

bool ScheduleServiceImpl::InRunTime(anet::vision::MsgScheduleTemplate& schedule) {
    auto date_time = anet::vision::util::GetCurrentDateTime();
    for (auto& unit : schedule.scheduleConfig) {
        if (unit.weekDay != date_time.Date().WeekDay()) {
            continue;
        }
        for (auto& runtime : unit.runTime) {
            auto time_begin    = anet::vision::util::HMSTime(runtime.timeBegin).ToInt();
            auto time_end      = anet::vision::util::HMSTime(runtime.timeEnd).ToInt();
            auto date_time_sec = date_time.Time().ToInt();
            if ((time_begin <= date_time_sec) && (date_time_sec <= time_end)) {
                return true;
            }
        }
    }
    return false;
}

bool ScheduleServiceImpl::InRunTime(const std::string& scheduleId,
                                    std::vector<anet::vision::MsgScheduleTemplate>& configs) {
    std::shared_lock<std::shared_mutex> lock(mtx_);
    auto it = std::find_if(configs.begin(), configs.end(), [&](const anet::vision::MsgScheduleTemplate& cfg) {
        return cfg.scheduleId == scheduleId;
    });

    if (it == configs.end()) {
        return false;
    }
    return InRunTime(*it);
}

bool ScheduleServiceImpl::InRunTime(const std::string& scheduleId) {
    if (InRunTime(scheduleId, config_default_)) {
        return true;
    }

    return InRunTime(scheduleId, config_);
}

// ── Pagination ──────────────────────────────────────────────────────────────

std::vector<anet::vision::MsgScheduleTemplate> ScheduleServiceImpl::Query(const std::string& group_id, int page_num,
                                                                   int page_size, size_t& total) {
    std::vector<anet::vision::MsgScheduleTemplate> infos;
    if ((page_num < 1) || (page_size < 1)) {
        return infos;
    }
    std::shared_lock<std::shared_mutex> lock(mtx_);
    size_t index       = 0;
    size_t index_start = (page_num - 1) * page_size;
    size_t index_end   = page_num * page_size;
    total              = config_.size() + config_default_.size();

    // Collect matching records from both default and user-defined configs
    auto collect = [&](const std::vector<anet::vision::MsgScheduleTemplate>& source) {
        for (const auto& info : source) {
            if (!group_id.empty() && group_id != info.groupId) {
                continue;
            }
            ++index;
            if (index > index_start && index <= index_end) {
                infos.push_back(info);
            } else if (index > index_end) {
                break;
            }
        }
    };

    collect(config_default_);
    collect(config_);

    return infos;
}

}  // namespace anet::vision::service
