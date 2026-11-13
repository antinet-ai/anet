#include <filesystem>
#include <limits>

#include "catch_amalgamated.hpp"
#include "util/ResourceBudget.h"

TEST_CASE("Storage resource budget is derived from the target filesystem", "[resource][storage]") {
    const auto budget =
        anet::vision::util::InspectStorageResourceBudget(std::filesystem::temp_directory_path().string(), 0, 0);
    REQUIRE(budget.valid);
    CHECK(budget.capacity_bytes > 0);
    CHECK(budget.available_bytes > 0);
    CHECK(budget.reserve_bytes == 0);
    CHECK(budget.usable_bytes == budget.available_bytes);

    const auto reserved = anet::vision::util::InspectStorageResourceBudget(
        std::filesystem::temp_directory_path().string(), budget.available_bytes, 0);
    REQUIRE(reserved.valid);
    CHECK(reserved.usable_bytes == 0);
}

TEST_CASE("Storage resource budget defaults match upload admission policy", "[resource][storage]") {
    CHECK(anet::vision::util::kDefaultStorageReserveBytes == 512ULL * 1024 * 1024);
    CHECK(anet::vision::util::kDefaultStorageReservePercent == 0);
}

TEST_CASE("Reclaimable storage extends usable budget safely", "[resource][storage]") {
    anet::vision::util::StorageResourceBudget budget;
    budget.valid        = true;
    budget.usable_bytes = 100;
    CHECK(anet::vision::util::UsableStorageBytesAfterReclaim(budget, 25) == 125);

    budget.usable_bytes = std::numeric_limits<std::uint64_t>::max() - 5;
    CHECK(anet::vision::util::UsableStorageBytesAfterReclaim(budget, 10) ==
          std::numeric_limits<std::uint64_t>::max());

    budget.valid = false;
    CHECK(anet::vision::util::UsableStorageBytesAfterReclaim(budget, 25) == 0);
}
