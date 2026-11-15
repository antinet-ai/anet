#include "catch_amalgamated.hpp"
/*
 * test_storage_clean_service_impl.cc — StorageCleanServiceImpl unit tests (DEBT-T01)
 *
 * Strategy: Test lifecycle safety (Start/Stop idempotency).
 * Actual cleanup logic depends on StorageSpace and file system state,
 * so we only verify Start/Stop contract and crash safety.
 */
#include <SQLiteCpp/SQLiteCpp.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>

#include "db/TaskEventDao.h"
#include "mock/MockAlarmRecordService.h"
#include "service/infra/impl/StorageCleanServiceImpl.h"
#include "support/ScopedPathOverride.h"
#include "support/ScopedServiceOverride.h"
#include "util/SealedMedia.h"
#include "util/UuidUtil.h"

using namespace anet::vision::service;

TEST_CASE("StorageCleanServiceImpl: Start then Stop lifecycle", "[StorageCleanService]") {
    const std::string root = "/tmp/anet_vision_storage_clean_service_test";
    anet::vision::test::ScopedPathOverride path_override(root, root);

    StorageCleanServiceImpl sut;

    SECTION("Start then Stop does not crash") {
        REQUIRE_NOTHROW(sut.Start());
        REQUIRE_NOTHROW(sut.Stop());
    }

    SECTION("Double stop is safe") {
        sut.Start();
        REQUIRE_NOTHROW(sut.Stop());
        REQUIRE_NOTHROW(sut.Stop());
    }

    SECTION("Stop without start is safe") {
        REQUIRE_NOTHROW(sut.Stop());
    }
}

TEST_CASE("StorageCleanServiceImpl: destructor calls Stop", "[StorageCleanService]") {
    const std::string root = "/tmp/anet_vision_storage_clean_service_test";
    anet::vision::test::ScopedPathOverride path_override(root, root);

    REQUIRE_NOTHROW([]() {
        StorageCleanServiceImpl sut;
        sut.Start();
        // destructor should call Stop
    }());
}

TEST_CASE("Storage cleanup defers a locked delete and removes files only after retry succeeds",
          "[StorageCleanService][storage-lock]") {
    namespace fs = std::filesystem;
    struct Directory {
        fs::path path = fs::temp_directory_path() / ("storage-lock-" + anet::vision::util::GenerateUUID());
        Directory() {
            fs::create_directories(path);
        }
        ~Directory() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } directory;
    anet::vision::test::ScopedPathOverride paths(directory.path.string(), directory.path.string());
    const auto dbPath = (directory.path / "alarms.db").string();
    SQLite::Database database(dbPath, SQLite::OPEN_READWRITE | SQLite::OPEN_CREATE);
    database.exec("PRAGMA journal_mode=WAL");
    database.setBusyTimeout(10);
    anet::vision::db::TaskEventDao events(database);
    events.CreateTable();
    database.exec("INSERT INTO t_commonEvent(rec_id) VALUES('retained')");

    AlarmQueryResult result;
    AlarmEventRecord event;
    event.id         = "retained";
    event.timestamp  = 1700000000000;
    event.extraFiles = "[\"_test.jpg\"]";
    result.behaviorList.push_back(event);
    const fs::path eventPath = anet::vision::path::GetEventPath(event.timestamp, false);
    fs::create_directories(eventPath);
    const auto image = eventPath / "retained_test.jpg";
    std::ofstream(image) << "kept until the database deletion succeeds";

    anet::vision::test::MockAlarmRecordService alarms;
    anet::vision::test::ScopedServiceOverride<IAlarmRecordService> registration(alarms);
    REQUIRE_CALL(alarms, QueryAlarmRecords(trompeloeil::_, 1)).TIMES(2).RETURN(result);
    REQUIRE_CALL(alarms, RemoveItems(std::vector<std::string>{"retained"}))
        .TIMES(2)
        .LR_SIDE_EFFECT(events.RemoveItems(_1));
    anet::vision::StorageSpace cleanup(directory.path.string(),
                                {fs::space(directory.path).available + 64 * 1024 * 1024});
    SQLite::Database blocker(dbPath, SQLite::OPEN_READWRITE);
    blocker.exec("BEGIN IMMEDIATE");
    REQUIRE_NOTHROW(cleanup.DoClean());
    REQUIRE(database.execAndGet("SELECT COUNT(*) FROM t_commonEvent").getInt() == 1);
    REQUIRE(fs::exists(image));

    blocker.exec("ROLLBACK");
    REQUIRE_NOTHROW(cleanup.DoClean());
    REQUIRE(database.execAndGet("SELECT COUNT(*) FROM t_commonEvent").getInt() == 0);
    REQUIRE_FALSE(fs::exists(image));
}

TEST_CASE("Alarms older than the retention are deleted with their media, newer ones kept",
          "[StorageCleanService][retention]") {
    namespace fs = std::filesystem;
    struct Directory {
        fs::path path = fs::temp_directory_path() / ("storage-retention-" + anet::vision::util::GenerateUUID());
        Directory() {
            fs::create_directories(path);
        }
        ~Directory() {
            std::error_code error;
            fs::remove_all(path, error);
            anet::vision::util::media::SetRetentionDays(0);
        }
    } directory;
    anet::vision::test::ScopedPathOverride paths(directory.path.string(), directory.path.string());
    anet::vision::util::media::SetRetentionDays(30);
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const int64_t day_ms = 24LL * 60 * 60 * 1000;

    AlarmQueryResult result;
    std::map<std::string, fs::path> pictures;
    for (const auto& [id, age_days] : std::vector<std::pair<std::string, int64_t>>{{"old", 31}, {"new", 1}}) {
        AlarmEventRecord event;
        event.id         = id;
        event.timestamp  = now_ms - age_days * day_ms;
        event.extraFiles = "[\"_full.jpg\"]";
        result.behaviorList.push_back(event);
        const fs::path eventPath = anet::vision::path::GetEventPath(event.timestamp, true);
        pictures[id]             = eventPath / (id + "_full.jpg");
        REQUIRE(anet::vision::util::media::WriteSealedFile(pictures[id].string(), "picture"));
    }
    anet::vision::test::MockAlarmRecordService alarms;
    anet::vision::test::ScopedServiceOverride<IAlarmRecordService> registration(alarms);
    REQUIRE_CALL(alarms, QueryAlarmRecords(trompeloeil::_, 1))
        .WITH(_1.timeEnd >= now_ms - 30 * day_ms && _1.timeEnd <= now_ms - 30 * day_ms + 60000 && _1.timeBegin > 0)
        .RETURN(result);
    REQUIRE_CALL(alarms, RemoveItems(std::vector<std::string>{"old"}));
    anet::vision::StorageSpace cleanup(directory.path.string(), {0});
    REQUIRE_NOTHROW(cleanup.DoClean());
    CHECK_FALSE(fs::exists(pictures["old"]));
    CHECK(fs::exists(pictures["new"]));
}
