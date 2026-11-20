#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "util/Listeners.h"

namespace anet::vision::media {
class PsStream;
}

namespace anet::vision::service::gb {

/// Receives GB28181 media at the site's media address (specs/0044, GBR-3):
/// RTP over UDP, and over TCP with RFC 4571 framing where the camera
/// connects to it. Only invited streams are taken, each from the inviting
/// device's address with its SSRC, and their PS payload goes in order to the
/// stream the demuxer reads. Control methods run on the platform's thread;
/// packet I/O runs on the receiver's own.
class MediaReceiver {
public:
    static constexpr int kMaxTcpConnections = 64;

    explicit MediaReceiver(const util::listeners::Address& address);
    ~MediaReceiver();
    MediaReceiver(const MediaReceiver&)            = delete;
    MediaReceiver& operator=(const MediaReceiver&) = delete;

    void Expect(uint32_t ssrc, const std::string& sourceIp, bool udp,
                std::shared_ptr<media::PsStream> stream);
    void Forget(uint32_t ssrc);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace anet::vision::service::gb
