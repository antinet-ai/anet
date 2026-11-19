// MessageLiveStreamHandler — Message Live Stream Handler implementation.

#include "api/MessageLiveStreamHandler.h"

#include "service/media/ILiveStreamService.h"
#include "util/ErrorCode.h"

namespace anet::vision {
MessageLiveStreamHandler::MessageLiveStreamHandler(service::ILiveStreamService& live_stream_service)
    : live_stream_service_(live_stream_service) {}

LiveStream::MsgRequestLiveStreamSend MessageLiveStreamHandler::Handle(
    LiveStream::MsgRequestLiveStreamRecv&& data, std::error_condition& errc) {
    LiveStream::MsgRequestLiveStreamSend retData{};
    errc = live_stream_service_.DescribeLiveStream(data.channelId, data.algorithmId, retData.resData.stream);
    return retData;
}

}  // namespace anet::vision
