#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/system/IConfigWriteService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockConfigWriteService : public anet::vision::service::IConfigWriteService {
public:
    MAKE_MOCK1(SetPictureQuality, anet::vision::util::ErrorEnum(anet::vision::CfgAlarmParamOverviewInfo), override);
    MAKE_MOCK0(ResetPictureQuality, anet::vision::util::ErrorEnum(), override);
    MAKE_MOCK1(SetAlarmVideoDuration, anet::vision::util::ErrorEnum(anet::vision::CfgAlarmParamVideoRecordInfo), override);
    MAKE_MOCK0(ResetAlarmVideoDuration, anet::vision::util::ErrorEnum(), override);
    MAKE_MOCK1(SetRebootParam, anet::vision::util::ErrorEnum(anet::vision::CfgRebootParamInfo), override);
    MAKE_MOCK0(ResetRebootParam, anet::vision::util::ErrorEnum(), override);
    MAKE_MOCK4(SetSystemLogo,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::vector<uint8_t>&,
                                      const std::string&),
               override);
    MAKE_MOCK1(SetDebugMode, void(bool), override);
    MAKE_MOCK1(SetShieldedActions, anet::vision::util::ErrorEnum(const std::vector<std::string>&), override);
    MAKE_MOCK3(SetPopUpParam, anet::vision::util::ErrorEnum(int, int, int), override);
    MAKE_MOCK1(SetRunMode, anet::vision::util::ErrorEnum(anet::vision::RunMode), override);
    MAKE_MOCK1(SetResourceLimit, anet::vision::util::ErrorEnum(bool), override);
};

}  // namespace anet::vision::test
