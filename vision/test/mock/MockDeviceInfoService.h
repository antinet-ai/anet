#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/system/IDeviceInfoService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockDeviceInfoService : public anet::vision::service::IDeviceInfoService {
public:
    MAKE_MOCK0(GetDeviceInfo, anet::vision::service::DeviceBasicInfo(), override);
    MAKE_MOCK1(GetHardwareResource, std::vector<anet::vision::service::HwResourceItem>(double&), override);
    MAKE_MOCK0(GetDevSn, std::string(), override);
    MAKE_MOCK0(GetDevModel, std::string(), override);
    MAKE_MOCK0(GetDevVersion, std::string(), override);
    MAKE_MOCK0(GetDevSpec, std::string(), override);
    MAKE_MOCK0(GetCpuUtilization, double(), override);
    MAKE_MOCK0(GetGpuUtilization, anet::vision::MsgGpuInfo(), override);
    MAKE_MOCK0(GetMemoryUtilization, anet::vision::MsgMemoryInfo(), override);
    MAKE_MOCK0(GetDiskUtilization, anet::vision::MsgDiskInfo(), override);
    MAKE_MOCK0(GetNetUtilization, anet::vision::MsgNetInfo(), override);
    MAKE_MOCK0(GetMacs, (std::vector<std::pair<std::string, std::string>>)(), override);
    MAKE_MOCK0(GetDevId, std::string(), override);
    MAKE_MOCK0(GetIPV4, std::string(), override);
    MAKE_MOCK0(GetAvailableGpuMemoryMB, int64_t(), override);
    MAKE_MOCK0(GetGpuNum, size_t(), override);
};

}  // namespace anet::vision::test
