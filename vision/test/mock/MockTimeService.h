#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/system/ITimeService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockTimeService : public anet::vision::service::ITimeService {
public:
    MAKE_MOCK1(GetTimeStatus, anet::vision::service::TimeStatus(std::vector<anet::vision::service::TimeZoneItem>&),
               override);
    MAKE_MOCK2(SyncNtp, anet::vision::util::ErrorEnum(const anet::vision::service::NtpConfig&, int), override);
    MAKE_MOCK2(SetTime, anet::vision::util::ErrorEnum(int64_t, int), override);
};

}  // namespace anet::vision::test
