#include "service/event/impl/ChannelEventNotifierImpl.h"

#include <stdexcept>
#include <utility>

#include "util/JsonStructUtil.h"
#include "util/Log.h"

namespace anet::vision::service {

ChannelEventNotifierImpl::ChannelEventNotifierImpl(EventSink sink)
    : sink_(std::move(sink)), outgoing_("EventNotifier channel QUE", kOutgoingEventLimit) {
    if (!sink_) {
        throw std::invalid_argument("the channel event notifier needs a sink for its events");
    }
    outgoing_.SetProcessor([this](anet::vision::CMsgOnEventsReq&& data) {
        std::string json;
        if (!anet::vision::util::EncodeJson(data, json)) {
            LOG_ERRO("{}", "An event could not be encoded for the service and is dropped");
            return;
        }
        sink_(json);
    });
}

ChannelEventNotifierImpl::~ChannelEventNotifierImpl() {
    outgoing_.Stop();
}

bool ChannelEventNotifierImpl::InitializeWebSocket(const std::string& hostIp, int port) {
    LOG_ERRO(
        "A WebSocket server on {}:{} refused: anet-vision opens no listener and pushes events to anet-serve",
        hostIp, port);
    return false;
}

void ChannelEventNotifierImpl::ShutdownWebSocket() {
    outgoing_.Stop();
}

void ChannelEventNotifierImpl::WebSocketEventPush(anet::vision::CMsgOnEventsReq& eventData) {
    if (!outgoing_.Insert(eventData)) {
        LOG_DEBUG("{}", "An event for the service was dropped because its queue is full or stopped");
    }
}

bool ChannelEventNotifierImpl::NotifyComplete(anet::vision::CMsgOnCompleteReq& /*req*/,
                                              anet::vision::CMsgOnCompleteRsp& /*rsp*/) {
    LOG_WARN("{}", "Msg:onComplete But No Cb");
    return false;
}

bool ChannelEventNotifierImpl::NotifyInfo(anet::vision::CMsgOnInfoReq& /*req*/,
                                          anet::vision::CMsgonInfoRsp& /*rsp*/) {
    LOG_WARN("{}", "Msg:onInfo But No Cb");
    return false;
}

bool ChannelEventNotifierImpl::GetVideoPlayUrl(anet::vision::CMsgGetVideoPlayReq& /*req*/,
                                               anet::vision::CMsgGetVideoPlayRsp& /*rsp*/) {
    LOG_WARN("{}", "Msg:getVideoPlay But No Cb");
    return false;
}

void ChannelEventNotifierImpl::SetEventPostQue(anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>& que) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    event_que_ = &que;
}

void ChannelEventNotifierImpl::ClearEventPostQue(
    const anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>& que) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    if (event_que_ == &que) {
        event_que_ = nullptr;
    }
}

void ChannelEventNotifierImpl::SetCollectPostQue(
    anet::vision::AsyncQueue<anet::vision::CMsgCollectRptReq>& que) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    collect_que_ = &que;
}

void ChannelEventNotifierImpl::SetFaceEventPostQue(
    anet::vision::AsyncQueue<anet::vision::CMsgFaceEventReq>& que) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    face_event_que_ = &que;
}

void ChannelEventNotifierImpl::EventPush(anet::vision::CMsgOnEventsReq& msg) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    if (event_que_) {
        event_que_->Insert(msg);
    }
}

void ChannelEventNotifierImpl::FaceEventPush(anet::vision::CMsgFaceEventReq& msg) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    if (face_event_que_) {
        face_event_que_->Insert(msg);
    } else {
        LOG_WARN("{}/{} Have Not Push. [PUSH QUEUE HAVE NOT REGIST]", msg.recordId, msg.messageId);
    }
}

void ChannelEventNotifierImpl::CollectPush(anet::vision::CMsgCollectRptReq& msg) {
    std::lock_guard<std::mutex> lock(post_queue_mtx_);
    if (collect_que_) {
        collect_que_->Insert(msg);
    } else {
        LOG_WARN("{} Have Not Push. [PUSH QUEUE HAVE NOT REGIST]", msg.messageId);
    }
}

}  // namespace anet::vision::service
