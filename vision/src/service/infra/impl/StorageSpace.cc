// StorageSpace — StorageSpace — Storage space management

#include "service/infra/impl/StorageSpace.h"

#include <SQLiteCpp/Exception.h>

#include <algorithm>
#include <chrono>
#include <filesystem>

#include "service/detail/ServiceRegistry.h"
#include "service/event/AlarmMediaActivity.h"
#include "service/event/IAlarmRecordService.h"
#include "util/DateTimeFormat.h"
#include "util/FormatString.h"
#include "util/JsonStructUtil.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/SafeParse.h"
#include "util/SealedMedia.h"

namespace fs = std::filesystem;

namespace anet::vision {

namespace {
    constexpr int64_t kSecondsPerDay            = 86400;
    constexpr size_t kEstimatedAlarmSize        = 2 * 1024 * 1024;   // ~2MB per alarm
    constexpr size_t kAvailableSpaceMargin      = 10 * 1024 * 1024;  // 10MB
    constexpr size_t kLogIntervalCycles         = 360;               // Log every ~30 minutes
    constexpr size_t kIdleCleanupIntervalCycles = 100;               // Run every ~10 minutes
    constexpr size_t kRetentionPageSize         = 500;
}  // namespace

StorageSpace::StorageSpace(const std::string& record_base_path, StorageSpaceParam config)
    : record_base_path_(record_base_path), config_(config) {}

void StorageSpace::ClearOldEventPath() {
    auto need_old_timestamp = removed_timestamp_ - kSecondsPerDay;
    if (need_old_timestamp <= 0) {
        return;
    }
    auto path      = anet::vision::path::GetEventRootPath();
    auto date_time = util::GetDateTime(need_old_timestamp);
    LOG_INFO("Old To : {}-{}-{}", date_time.Date().Year(), date_time.Date().Month(), date_time.Date().Day());
    int old_date = date_time.Date().Year() * 10000 + date_time.Date().Month() * 100 + date_time.Date().Day();
    std::error_code err;
    for (auto& year : fs::directory_iterator(path, err)) {
        int year_num = util::ParseInt(year.path().filename().string());
        for (auto& mounth : fs::directory_iterator(year, err)) {
            int month_num = util::ParseInt(mounth.path().filename().string());
            for (auto& day : fs::directory_iterator(mounth, err)) {
                int day_num = util::ParseInt(day.path().filename().string());
                int date    = year_num * 10000 + month_num * 100 + day_num;
                if (date < old_date) {
                    LOG_INFO("date:{} Rmv", date);
                    fs::remove_all(day, err);
                }
            }
        }
    }
}

// src_dir = /userdata/record/camera or disk path
void StorageSpace::ClearEmptyDocument(const std::string& camera_path, const util::DateTime& date_time,
                                      bool force) {
    // Subdirectory: /userdata/record/camera/2022/06/06
    std::error_code err;

    int today = date_time.Date().Year() * 10000 + date_time.Date().Month() * 100 + date_time.Date().Day();

    for (auto& year : fs::directory_iterator(camera_path, err)) {
        int year_num    = util::ParseInt(year.path().filename().string());
        int month_count = 0;
        for (auto& mounth : fs::directory_iterator(year, err)) {
            month_count++;
            int month_num = util::ParseInt(mounth.path().filename().string());
            int day_count = 0;
            for (auto& day : fs::directory_iterator(mounth, err)) {
                day_count++;
                int day_num = util::ParseInt(day.path().filename().string());
                int date    = year_num * 10000 + month_num * 100 + day_num;
                if (date == today)  // Skip today's data
                {
                    continue;
                }
                int file_count = 0;
                // Force mode: delete the entire day directory
                if (!force) {
                    for (auto& item : fs::directory_iterator(day, err)) {
                        if (fs::is_directory(item, err))  // Filter . and ..
                        {
                            continue;
                        }
                        // Temporary file
                        std::string filename = item.path().filename().string();  // Get filename
                        if (filename.size() >= 4 && filename.substr(filename.size() - 4) == ".tmp") {
                            // Skip files ending with ".tmp"
                            continue;
                        }

                        file_count++;
                    }
                }
                if (0 == file_count) {
                    LOG_INFO("delete empty day file:{} ", day.path());
                    fs::remove_all(day, err);
                }
            }
            if (0 == day_count) {
                auto year_month       = year_num * 10000 + month_num * 100;
                auto today_year_month = date_time.Date().Year() * 10000 + date_time.Date().Month() * 100;
                if (year_month == today_year_month)  // Skip current month's files
                {
                    continue;
                } else {
                    LOG_INFO("delete empty mounth file:{} ", mounth.path());
                    fs::remove_all(mounth, err);
                }
            }
        }
        if (0 == month_count) {
            if (year_num == date_time.Date().Year())  // Skip current year's files
            {
                continue;
            } else {
                LOG_INFO("delete empty year file:{} ", year.path());
                fs::remove_all(year, err);
            }
        }
    }
}

void StorageSpace::IdleOperationFunction() {
    auto date_time = util::GetCurrentDateTime();
    // Run empty-folder cleanup during midnight hours
    if ((date_time.Time().Hour() < 1) || (date_time.Time().Hour() > 5))
        return;

    // Event path: non-force — don't delete if directory contains files
    ClearEmptyDocument(anet::vision::path::GetEventRootPath(), date_time);
    // Web root path: force delete — remove even if directory contains files
    ClearEmptyDocument(anet::vision::path::GetWebRootPath(), date_time, true);

    ClearOldEventPath();
}

// Space deletion strategy — remove a certain amount of data
void StorageSpace::DelSpaceLmtStgy(size_t del_size) {
    size_t alarm_unit_size = kEstimatedAlarmSize;
    service::AlarmQueryCondition queryEvent{};
    queryEvent.pageNum           = 1;
    queryEvent.pageSize          = del_size / alarm_unit_size + 1;
    queryEvent.bExportTotalCount = false;
    LOG_INFO("Del {}-{}", queryEvent.pageNum, queryEvent.pageSize);
    // Query in order — delete oldest first
    auto event_rsts =
        service::ServiceRegistry::Instance().Get<service::IAlarmRecordService>().QueryAlarmRecords(queryEvent,
                                                                                                   1);
    if (event_rsts.behaviorList.empty()) {
        LOG_INFO("{}", "Need Old Event, But Event is Empty.");
        return;
    }

    DeleteAlarms(event_rsts.behaviorList);
}

// Deletes alarms with their files, each under its media lease.
void StorageSpace::DeleteAlarms(const std::vector<service::AlarmEventRecord>& items) {
    // Delete database records
    std::vector<std::string> idGroup;
    std::vector<service::AlarmEventRecord> selected;
    std::vector<std::unique_ptr<service::AlarmMediaLease>> leases;
    for (const auto& item : items) {
        auto lease = service::AlarmMediaLease::TryDelete(item.id);
        if (!lease)
            continue;
        idGroup.push_back(item.id);
        selected.push_back(item);
        leases.push_back(std::move(lease));
    }
    if (idGroup.empty())
        return;
    service::ServiceRegistry::Instance().Get<service::IAlarmRecordService>().RemoveItems(idGroup);
    std::error_code ec;
    // Delete alarm files
    for (auto& event : selected) {
        removed_timestamp_ = event.timestamp;
        std::vector<std::string> extraFiles;
        (void)util::DecodeJson(event.extraFiles, extraFiles);
        auto path = anet::vision::path::GetEventPath(event.timestamp, false);
        for (auto file : extraFiles) {
            auto file_name = (fs::path(path) / (event.id + file)).string();

            fs::remove(file_name, ec);
        }

        auto mp4FileName = (fs::path(path) / (event.id + "_video.mp4")).string();
        fs::remove(mp4FileName, ec);
        auto mpTmpFileName = (fs::path(path) / (event.id + "_video.tmp")).string();
        fs::remove(mpTmpFileName, ec);
        auto overviewFileName = (fs::path(path) / (event.id + "_overview.json")).string();
        fs::remove(overviewFileName, ec);
        auto jsonFileName = (fs::path(path) / (event.id + ".json")).string();
        fs::remove(jsonFileName, ec);
    }
}

// Alarms older than the site's records retention go with their media
// (specs/0040, VEV-4), oldest first, a page at a time.
void StorageSpace::DeleteExpiredAlarms() {
    const auto days = util::media::RetentionDays();
    if (days == 0) {
        return;
    }
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const auto cutoff_ms = now_ms - static_cast<int64_t>(days) * 24 * 60 * 60 * 1000;
    while (true) {
        service::AlarmQueryCondition query{};
        query.timeBegin         = 1;
        query.timeEnd           = cutoff_ms;
        query.pageNum           = 1;
        query.pageSize          = kRetentionPageSize;
        query.bExportTotalCount = false;
        auto found =
            service::ServiceRegistry::Instance().Get<service::IAlarmRecordService>().QueryAlarmRecords(query,
                                                                                                       1);
        std::vector<service::AlarmEventRecord> expired;
        for (const auto& item : found.behaviorList) {
            if (item.timestamp < cutoff_ms)
                expired.push_back(item);
        }
        if (expired.empty())
            return;
        LOG_INFO("Deleting {} alarms older than {} days", expired.size(), days);
        DeleteAlarms(expired);
        if (expired.size() < kRetentionPageSize)
            return;
    }
}

void StorageSpace::DoClean() {
    // Log every 30 minutes
    if (0 == index_ % kLogIntervalCycles) {
        LOG_INFO("Space Check {}", index_);
    }

    std::error_code err;
    auto space_info = fs::space(record_base_path_, err);
    if (space_info.available + kAvailableSpaceMargin < config_.storage_reserve_space) {
        try {
            DelSpaceLmtStgy(config_.storage_reserve_space - space_info.available);
        } catch (const SQLite::Exception& error) {
            // A concurrent writer can keep this cycle from deleting records.
            // Leave their files intact and retry on the next scheduled cycle.
            LOG_WARN("Storage cleanup deferred until next cycle: {}", error.what());
            ++index_;
            return;
        }
    }

    // Run approximately every 10 minutes
    if (0 == index_ % kIdleCleanupIntervalCycles) {
        try {
            DeleteExpiredAlarms();
        } catch (const SQLite::Exception& error) {
            LOG_WARN("Retention cleanup deferred until next cycle: {}", error.what());
        }
        IdleOperationFunction();
    }

    index_++;
}

}  // namespace anet::vision
