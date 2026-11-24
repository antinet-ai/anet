#include <chrono>
#include <filesystem>

#include "catch_amalgamated.hpp"
#include "service/task/impl/ScheduleServiceImpl.h"
#include "support/ScopedCurrentPath.h"
#include "support/ScopedPathOverride.h"
#include "util/PathUtil.h"

using namespace anet::vision::service;
using namespace anet::vision;

namespace {

class ScopedDirectoryRemoval final {
public:
    explicit ScopedDirectoryRemoval(std::filesystem::path path) : path_(std::move(path)) {}

    ~ScopedDirectoryRemoval() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

private:
    std::filesystem::path path_;
};

}  // namespace

TEST_CASE("ScheduleServiceImpl: time template CRUD", "[schedule-service]") {
    // Set up an isolated directory for this test
    std::string testBaseDir =
        "/tmp/anet_vision_test_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(testBaseDir);
    ScopedDirectoryRemoval cleanup(testBaseDir);
    anet::vision::test::ScopedCurrentPath current_path(testBaseDir);
    anet::vision::test::ScopedPathOverride path_override(testBaseDir, testBaseDir);
    ScheduleServiceImpl sut;

    SECTION("Init loads the default templates") {
        std::string defaultId = sut.GetDefaultId();
        REQUIRE(defaultId == "e89c6c6385e5454b35cde0d1653vg");
        REQUIRE(sut.Exist(defaultId) == true);

        std::string name;
        REQUIRE(sut.Exist(defaultId, name) == true);
        REQUIRE(name == "Full Time");
    }

    SECTION("Add and Query methods") {
        MsgScheduleTemplate tpl;
        tpl.scheduleName = "Test Schedule";
        std::string newId;
        REQUIRE(sut.Add(tpl, newId) == anet::vision::util::ErrorEnum::Success);
        REQUIRE(!newId.empty());
        REQUIRE(sut.Exist(newId) == true);

        size_t total = 0;
        auto list    = sut.Query("", 1, 10, total);
        // Default configs (3) + newly added (1) = 4
        REQUIRE(total == 4);
        REQUIRE(list.size() == 4);

        SECTION("Update changes user templates but not default templates") {
            MsgScheduleTemplate updateTpl = tpl;
            updateTpl.scheduleName        = "Updated Schedule";
            updateTpl.scheduleId          = newId;
            REQUIRE(sut.Update(updateTpl) == anet::vision::util::ErrorEnum::Success);

            std::string defaultId = sut.GetDefaultId();
            MsgScheduleTemplate defTpl;
            defTpl.scheduleId = defaultId;
            REQUIRE(sut.Update(defTpl) == anet::vision::util::ErrorEnum::DefaultCantBeUpdate);
        }

        SECTION("Delete removes user templates but not default templates") {
            REQUIRE(sut.Delete(newId) == anet::vision::util::ErrorEnum::Success);
            REQUIRE(sut.Exist(newId) == false);

            std::string defaultId = sut.GetDefaultId();
            REQUIRE(sut.Delete(defaultId) == anet::vision::util::ErrorEnum::DefaultCantBeDelete);
        }
    }

    SECTION("InRunTime logic") {
        std::string defaultId = sut.GetDefaultId();
        // The Full Time template must be true at any time
        REQUIRE(sut.InRunTime(defaultId) == true);
    }
}

TEST_CASE("ScheduleServiceImpl managed IDs survive restart and report failed persistence",
          "[schedule-service][management]") {
    auto root = std::filesystem::temp_directory_path() /
                ("anet-vision-managed-schedule-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    ScopedDirectoryRemoval cleanup(root);
    anet::vision::test::ScopedCurrentPath current(root);
    anet::vision::test::ScopedPathOverride paths(root.string(), root.string());
    MsgScheduleTemplate schedule;
    schedule.scheduleId   = "managed-schedule";
    schedule.scheduleName = "Managed";
    {
        ScheduleServiceImpl service;
        REQUIRE(service.PutManaged(schedule) == util::ErrorEnum::Success);
        REQUIRE(service.PutManaged(schedule) == util::ErrorEnum::Success);
        size_t count = 0;
        service.Query("", 1, 100, count);
        REQUIRE(count == 4);
    }
    ScheduleServiceImpl service;
    REQUIRE(service.Exist(schedule.scheduleId));
    auto file = std::filesystem::path(anet::vision::path::GetCfgPath()) / "scheduleTemplate.json";
    std::filesystem::remove(file);
    std::filesystem::create_directory(file);
    schedule.scheduleId = "must-not-appear";
    REQUIRE(service.PutManaged(schedule) == util::ErrorEnum::SysErr);
    REQUIRE_FALSE(service.Exist(schedule.scheduleId));
}
