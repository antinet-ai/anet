#pragma once

#include <functional>
#include <mutex>
#include <string>

#include "service/event/IEventNotifier.h"

namespace anet::vision::service {

class ChannelEventNotifierImpl final : public IEventNotifier {
public:
    using EventSink = std::function<void(const std::string& json)>;

    static constexpr std::size_t kOutgoingEventLimit = 100;

    explicit ChannelEventNotifierImpl(EventSink sink);
    ~ChannelEventNotifierImpl() override;

    ChannelEventNotifierImpl(const ChannelEventNotifierImpl&)            = delete;
    ChannelEventNotifierImpl& operator=(const ChannelEventNotifierImpl&) = delete;

    bool InitializeWebSocket(const std::string& hostIp, int port) override;
    void ShutdownWebSocket() override;

    void WebSocketEventPush(anet::vision::CMsgOnEventsReq& eventData) override;
    bool NotifyComplete(anet::vision::CMsgOnCompleteReq& req, anet::vision::CMsgOnCompleteRsp& rsp) override;
    bool NotifyInfo(anet::vision::CMsgOnInfoReq& req, anet::vision::CMsgonInfoRsp& rsp) override;
    bool GetVideoPlayUrl(anet::vision::CMsgGetVideoPlayReq& req,
                         anet::vision::CMsgGetVideoPlayRsp& rsp) override;

    void SetEventPostQue(anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>& que) override;
    void ClearEventPostQue(const anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>& que) override;
    void SetCollectPostQue(anet::vision::AsyncQueue<anet::vision::CMsgCollectRptReq>& que) override;
    void SetFaceEventPostQue(anet::vision::AsyncQueue<anet::vision::CMsgFaceEventReq>& que) override;

    void EventPush(anet::vision::CMsgOnEventsReq& msg) override;
    void FaceEventPush(anet::vision::CMsgFaceEventReq& msg) override;
    void CollectPush(anet::vision::CMsgCollectRptReq& msg) override;

private:
    EventSink sink_;
    anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq> outgoing_;

    std::mutex post_queue_mtx_;
    anet::vision::AsyncQueue<anet::vision::CMsgOnEventsReq>* event_que_{nullptr};
    anet::vision::AsyncQueue<anet::vision::CMsgFaceEventReq>* face_event_que_{nullptr};
    anet::vision::AsyncQueue<anet::vision::CMsgCollectRptReq>* collect_que_{nullptr};
};

}  // namespace anet::vision::service
