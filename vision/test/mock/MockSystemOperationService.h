#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/system/ISystemOperationService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockSystemOperationService : public anet::vision::service::ISystemOperationService {
public:
    MAKE_MOCK1(RebootDevice, void(const std::string&), override);
    MAKE_MOCK1(ResetDevice, void(const std::string&), override);
    MAKE_MOCK2(ExportLogs, anet::vision::util::ErrorEnum(std::string&, std::string&), override);
    MAKE_MOCK1(Upgrade, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK3(CheckUpgradeSpace,
               anet::vision::util::ErrorEnum(std::uint64_t, bool, anet::vision::service::UpgradeSpaceStatus&), override);
    MAKE_MOCK0(ShowThreadDebugInfo, void(), override);
};

}  // namespace anet::vision::test
