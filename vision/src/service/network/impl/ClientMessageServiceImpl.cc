// ClientMessageServiceImpl — ClientMessageService implementation — handles platform HTTP API calls

#include "service/network/impl/ClientMessageServiceImpl.h"

#include "util/Log.h"

namespace anet::vision::service {

bool ClientMessageServiceImpl::FetchAlgorithmConfig(anet::vision::CMsgAlgorithmProcessConfigNGReq& /*req*/,
                                                    anet::vision::CMsgAlgorithmProcessConfigNGRsp& /*rsp*/) {
    LOG_WARN("{}", "Msg:algorithmProcessConfigNG But No Cb");
    return false;
}

bool ClientMessageServiceImpl::FetchVideoPlayUrl(anet::vision::CMsgGetVideoPlayReq& /*req*/,
                                                 anet::vision::CMsgGetVideoPlayRsp& /*rsp*/) {
    LOG_WARN("{}", "Msg:getVideoPlay But No Cb");
    return false;
}

void ClientMessageServiceImpl::NodeOperatorEventPush(anet::vision::MsgOperateNodeRecv& data) {
    LOG_WARN("{} Have Not Push. [PUSH QUEUE HAVE NOT REGIST]", data.operateType);
}

}  // namespace anet::vision::service
