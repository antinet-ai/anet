#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/network/IClientMessageService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockClientMessageService : public anet::vision::service::IClientMessageService {
public:
    MAKE_MOCK2(FetchAlgorithmConfig,
               bool(anet::vision::CMsgAlgorithmProcessConfigNGReq&, anet::vision::CMsgAlgorithmProcessConfigNGRsp&),
               override);
    MAKE_MOCK2(FetchVideoPlayUrl, bool(anet::vision::CMsgGetVideoPlayReq&, anet::vision::CMsgGetVideoPlayRsp&), override);
    MAKE_MOCK1(NodeOperatorEventPush, void(anet::vision::MsgOperateNodeRecv&), override);
};

}  // namespace anet::vision::test
