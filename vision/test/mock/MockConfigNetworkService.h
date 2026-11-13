#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/system/IConfigNetworkService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockConfigNetworkService : public anet::vision::service::IConfigNetworkService {
public:
    MAKE_MOCK0(GetHttpInterfaceParam, anet::vision::service::HttpPushParam(), override);
    MAKE_MOCK1(SetHttpInterfaceParam, anet::vision::util::ErrorEnum(const anet::vision::service::HttpPushParam&), override);
    MAKE_MOCK0(GetMqttParam, anet::vision::service::MqttParam(), override);
    MAKE_MOCK1(SetMqttParam, anet::vision::util::ErrorEnum(const anet::vision::service::MqttParam&), override);
    MAKE_MOCK0(GetIotNetworkParam, anet::vision::service::IotNetworkParam(), override);
    MAKE_MOCK3(SetIotNetworkParam, anet::vision::util::ErrorEnum(const std::string&, const std::string&, int),
               override);
};

}  // namespace anet::vision::test
