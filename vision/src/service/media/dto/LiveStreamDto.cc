// LiveStreamDto — LiveStream DTO definitions (extracted from MessageLiveStreamHandler.h)

#include "LiveStreamDto.h"

#include <nlohmann/json.hpp>

#include "util/JsonFieldOpt.h"
#include "util/LimitedTypeJson.h"

// Auto-generated JSON serialization
namespace anet::vision::LiveStream {
void to_json(nlohmann::json& j, const MsgRequestLiveStreamRecv& v) {
    to_json(j, static_cast<const MsgRecvHead&>(v));
    j["channelId"]   = v.channelId;
    j["algorithmId"] = v.algorithmId;
}

void from_json(const nlohmann::json& j, MsgRequestLiveStreamRecv& v) {
    from_json(j, static_cast<MsgRecvHead&>(v));
    JSON_OPT(j, v, channelId);
    JSON_OPT(j, v, algorithmId);
}

void to_json(nlohmann::json& j, const MsgRequestLiveStreamSend& v) {
    to_json(j, static_cast<const MsgSendHead&>(v));
    j["resData"] = v.resData;
}

void from_json(const nlohmann::json& j, MsgRequestLiveStreamSend& v) {
    from_json(j, static_cast<MsgSendHead&>(v));
    JSON_OPT(j, v, resData);
}

void from_json(const nlohmann::json& j, LiveStreamInfo& v) {
    JSON_OPT(j, v, protocol);
    JSON_OPT(j, v, flvUrl);
}

void to_json(nlohmann::json& j, const LiveStreamInfo& v) {
    j["protocol"] = v.protocol;
    j["flvUrl"]   = v.flvUrl;
}

void from_json(const nlohmann::json& j, LiveStreamResData& v) {
    JSON_OPT(j, v, stream);
}

void to_json(nlohmann::json& j, const LiveStreamResData& v) {
    j["stream"] = v.stream;
}

}  // namespace anet::vision::LiveStream
