// LiveStream DTO definitions (extracted from MessageLiveStreamHandler.h)

#pragma once

#include <system_error>

#include "util/dto/ServerMsgTypes.h"

namespace anet::vision {
namespace LiveStream {
    struct MsgRequestLiveStreamRecv : public MsgRecvHead {
        std::string channelId;
        std::string algorithmId;
    };

    void to_json(nlohmann::json& j, const MsgRequestLiveStreamRecv& v);
    void from_json(const nlohmann::json& j, MsgRequestLiveStreamRecv& v);

    // Where a browser plays a live view: the service's HTTP-FLV route on the
    // console's own origin (specs/0043, LIV-7).
    struct LiveStreamInfo {
        std::string protocol{"http-flv"};
        std::string flvUrl;
        friend void to_json(nlohmann::json& j, const LiveStreamInfo& v);
        friend void from_json(const nlohmann::json& j, LiveStreamInfo& v);
    };

    struct LiveStreamResData {
        LiveStreamInfo stream;
        friend void to_json(nlohmann::json& j, const LiveStreamResData& v);
        friend void from_json(const nlohmann::json& j, LiveStreamResData& v);
    };

    //
    struct MsgRequestLiveStreamSend : public MsgSendHead {
        LiveStreamResData resData;
    };

    void to_json(nlohmann::json& j, const MsgRequestLiveStreamSend& v);
    void from_json(const nlohmann::json& j, MsgRequestLiveStreamSend& v);

}  // namespace LiveStream
}  // namespace anet::vision
