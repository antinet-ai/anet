// ClientMessageService implementation — handles platform HTTP API calls

#pragma once

#include "service/network/IClientMessageService.h"

namespace anet::vision::service {

class ClientMessageServiceImpl : public IClientMessageService {
public:
    ClientMessageServiceImpl() = default;

    bool FetchAlgorithmConfig(anet::vision::CMsgAlgorithmProcessConfigNGReq& req,
                              anet::vision::CMsgAlgorithmProcessConfigNGRsp& rsp) override;
    bool FetchVideoPlayUrl(anet::vision::CMsgGetVideoPlayReq& req, anet::vision::CMsgGetVideoPlayRsp& rsp) override;
    void NodeOperatorEventPush(anet::vision::MsgOperateNodeRecv& data) override;
};

}  // namespace anet::vision::service
