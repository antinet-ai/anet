#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <thread>

#include "catch_amalgamated.hpp"
#include "service/detail/ServiceRegistry.h"
#include "service/gb28181/impl/Gb28181ManagementImpl.h"
#include "service/gb28181/impl/GbSipProtocol.h"
#include "media/PsStreamHub.h"
#include "support/ScopedEgress.h"
#include "util/Egress.h"
#include "util/Listeners.h"
#include "util/PathUtil.h"

namespace {
using Json                      = nlohmann::json;
namespace gb                    = anet::vision::service::gb;
constexpr const char* deviceId  = "34020000001110000001";
constexpr const char* channelId = "34020000001320000002";
struct Root {
    std::string previous = anet::vision::path::GetBaseDir(), previousApp = anet::vision::path::GetAppBaseDir();
    std::string root =
        (std::filesystem::temp_directory_path() / ("anet-vision-gb-runtime-" + gb::RandomHex())).string();
    Root() {
        anet::vision::path::OverrideRootPathForTest(root, root);
    }
    ~Root() {
        anet::vision::path::OverrideRootPathForTest(previous, previousApp);
        std::filesystem::remove_all(root);
    }
};
int FreePort() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE(bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    socklen_t length = sizeof(address);
    REQUIRE(getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) == 0);
    const int port = ntohs(address.sin_port);
    close(fd);
    return port;
}
class Camera {
public:
    int fd{-1};
    std::string input;
    explicit Camera(int port, bool udp = false) {
        fd = socket(AF_INET, udp ? SOCK_DGRAM : SOCK_STREAM, 0);
        REQUIRE(fd >= 0);
        sockaddr_in address{};
        address.sin_family      = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port        = htons(port);
        REQUIRE(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    }
    ~Camera() {
        if (fd >= 0)
            close(fd);
    }
    void Send(const std::string& bytes) {
        REQUIRE(send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(bytes.size()));
    }
    gb::Message Read(int timeoutSeconds = 5) {
        gb::Message message;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSeconds);
        while (!gb::Pop(input, message)) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            pollfd descriptor{fd, POLLIN, 0};
            if (poll(&descriptor, 1, 100) <= 0)
                continue;
            char data[16384];
            const auto count = recv(fd, data, sizeof(data), 0);
            REQUIRE(count > 0);
            input.append(data, count);
        }
        return message;
    }
};
// The site's GB28181 addresses for one test, as the hello would hand them.
struct Listening {
    int sip{FreePort()};
    int media{FreePort()};
    Listening() {
        anet::vision::util::listeners::Set set;
        set.gb28181 = anet::vision::util::listeners::Gb28181{
            {"127.0.0.1", static_cast<std::uint16_t>(sip)}, {"127.0.0.1", static_cast<std::uint16_t>(media)}};
        anet::vision::util::listeners::Configure(set);
    }
    ~Listening() {
        anet::vision::util::listeners::Configure({});
    }
};
std::string Ssrc(const gb::Message& invite) {
    const auto start = invite.body.find("y=");
    REQUIRE(start != std::string::npos);
    return invite.body.substr(start + 2, invite.body.find_first_of("\r\n", start) - start - 2);
}
std::string Rtp(uint16_t sequence, uint32_t ssrc, size_t payload = 8) {
    std::string packet(12 + payload, '\0');
    packet[0] = char(0x80);
    packet[1] = 96;
    packet[2] = char(sequence >> 8);
    packet[3] = char(sequence & 255);
    for (int index = 0; index < 4; ++index)
        packet[8 + index] = char(ssrc >> (24 - index * 8));
    packet[12] = char(0xba);
    return packet;
}
// Sends RTP from a camera the way its SDP answer said: RFC 4571 over TCP to
// the media address, or plain UDP.
class MediaSender {
public:
    int fd{-1};
    MediaSender(int port, bool udp) {
        fd = socket(AF_INET, udp ? SOCK_DGRAM : SOCK_STREAM, 0);
        REQUIRE(fd >= 0);
        sockaddr_in address{};
        address.sin_family      = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port        = htons(port);
        REQUIRE(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
        udp_ = udp;
    }
    ~MediaSender() {
        close(fd);
    }
    void Send(const std::string& packet) {
        REQUIRE(TrySend(packet));
    }
    // False once the receiver has closed the connection.
    bool TrySend(const std::string& packet) {
        const auto wire =
            udp_ ? packet : std::string(1, char(packet.size() >> 8)) + char(packet.size() & 255) + packet;
        return send(fd, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size());
    }

private:
    bool udp_{false};
};
std::string Packet(const std::string& method, const std::string& body = "", const std::string& extra = "",
                   const std::string& id = deviceId) {
    return method +
           " sip:34020000002000000001@3402000000 SIP/2.0\r\nVia: SIP/2.0/TCP "
           "127.0.0.1:15060;branch=z9hG4bKfixture\r\nFrom: <sip:" +
           id + "@3402000000>;tag=camera\r\nTo: <sip:" + id + "@3402000000>\r\nCall-ID: fixture\r\nCSeq: 1 " +
           method + "\r\nContact: <sip:" + id + "@127.0.0.1:15060>\r\n" + extra +
           "Content-Type: Application/MANSCDP+xml\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\n\r\n" + body;
}
std::string Authorization(const gb::Message& challenge, bool correct = true) {
    const auto header = challenge.Header("www-authenticate");
    const auto start  = header.find("nonce=\"");
    REQUIRE(start != std::string::npos);
    const auto nonce      = header.substr(start + 7, header.find('"', start + 7) - start - 7);
    const std::string uri = "sip:34020000002000000001@3402000000";
    const auto digest     = gb::Md5(
        gb::Md5(std::string("auth-account:3402000000:") + (correct ? "fixture-password" : "incorrect")) +
        ":" + nonce + ":00000001:fixture:auth:" + gb::Md5("REGISTER:" + uri));
    return "Authorization: Digest username=\"auth-account\",realm=\"3402000000\",nonce=\"" + nonce +
           "\",uri=\"" + uri + "\",response=\"" + digest + "\",qop=auth,nc=00000001,cnonce=\"fixture\"\r\n";
}
std::string Catalog(const std::string& sn, const std::string& channel, int total = 1) {
    return "<Response><CmdType>Catalog</CmdType><SN>" + sn + "</SN><DeviceID>" + deviceId +
           "</DeviceID><SumNum>" + std::to_string(total) + "</SumNum><DeviceList Num=\"1\"><Item><DeviceID>" +
           channel +
           "</DeviceID><Name>Fixture channel</Name><Status>ON</Status></Item></DeviceList></Response>";
}
}  // namespace
TEST_CASE("Managed GB challenges registration then catalogs and invites a distinct video channel",
          "[gb28181][gb-managed]") {
    const bool udpMedia = GENERATE(false, true);
    Root root;
    Listening listening;
    anet::vision::test::ScopedEgress egress({});
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const int port = listening.sip;
    CHECK_THROWS_WITH(service.Execute({{"action", "savePlatform"}, {"enabled", true}, {"sipPort", 5060}}),
                      "listeners_set_by_site");
    CHECK(service.Execute({{"action", "list"}})["sipAddress"] == "127.0.0.1:" + std::to_string(listening.sip));
    CHECK(service.Execute({{"action", "list"}})["mediaAddress"] == "127.0.0.1:" + std::to_string(listening.media));
    CHECK_THROWS(service.Execute({{"action", "saveDevice"}, {"id", deviceId}}));
    service.Execute({{"action", "saveDevice"},
                     {"id", deviceId},
                     {"username", "auth-account"},
                     {"password", "fixture-password"},
                     {"mediaTransport", udpMedia ? "udp" : "tcp"}});
    const auto publicState = service.Execute({{"action", "list"}});
    CHECK(publicState.dump().find("fixture-password") == std::string::npos);
    CHECK(publicState.dump().find("ha1") == std::string::npos);
    CHECK_THROWS(service.Execute({{"action", "savePlatform"}, {"realm", "4402000000"}}));
    Camera camera(port);
    camera.Send(Packet("REGISTER"));
    auto challenge = camera.Read();
    REQUIRE(challenge.status == 401);
    camera.Send(Packet("REGISTER", "", Authorization(challenge, false)));
    challenge = camera.Read();
    REQUIRE(challenge.status == 401);
    const auto auth = Authorization(challenge);
    camera.Send(Packet("REGISTER", "", auth));
    REQUIRE(camera.Read().status == 200);
    auto query = camera.Read();
    REQUIRE(query.method == "MESSAGE");
    REQUIRE(query.body.find("<CmdType>Catalog</CmdType>") != std::string::npos);
    const auto start = query.body.find("<SN>");
    const auto sn    = query.body.substr(start + 4, query.body.find("</SN>") - start - 4);
    // A consumed nonce cannot authenticate again.
    camera.Send(Packet("REGISTER", "", auth));
    REQUIRE(camera.Read().status == 401);
    camera.Send(Packet("MESSAGE", Catalog(sn, "34020000001320000001", 2)));
    REQUIRE(camera.Read().status == 200);
    CHECK_THROWS(service.Execute(
        {{"action", "validateChannel"}, {"deviceId", deviceId}, {"channelId", "34020000001320000001"}}));
    camera.Send(Packet("MESSAGE", Catalog(sn, channelId, 2)));
    REQUIRE(camera.Read().status == 200);
    CHECK(service.Execute(
              {{"action", "validateChannel"}, {"deviceId", deviceId}, {"channelId", channelId}})["name"] ==
          "Fixture channel");
    service.Ensure(channelId);
    auto invite = camera.Read();
    REQUIRE(invite.method == "INVITE");
    CHECK(gb::User(invite.uri) == channelId);
    CHECK(gb::User(invite.Header("to")) == channelId);
    const auto mediaPort = std::to_string(listening.media);
    CHECK(invite.body.find("c=IN IP4 127.0.0.1") != std::string::npos);
    CHECK(invite.body.find(mediaPort + (udpMedia ? " RTP/AVP 96" : " TCP/RTP/AVP 96")) != std::string::npos);
    CHECK((invite.body.find("a=setup:passive") != std::string::npos) == !udpMedia);
    auto answer           = gb::Response(invite, 200, "Content-Type: application/sdp\r\n");
    const std::string sdp = "v=0\r\nm=video 19002 " + std::string(udpMedia ? "RTP/AVP" : "TCP/RTP/AVP") +
                            " 96\r\na=rtpmap:96 PS/90000\r\na=sendonly\r\n";
    answer.replace(answer.find("Content-Length: 0"), 17, "Content-Length: " + std::to_string(sdp.size()));
    answer += sdp;
    camera.Send(answer);
    auto ack = camera.Read();
    CHECK(ack.method == "ACK");
    CHECK(ack.Header("call-id") == invite.Header("call-id"));
    camera.Send(answer);
    CHECK(camera.Read().method == "ACK");
    // Uses within the report interval are counted and reported together.
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    anet::vision::util::egress::FlushDue();
    CHECK(std::count_if(egress.reports.begin(), egress.reports.end(), [](const auto& report) {
              return std::get<0>(report) == "camera" && std::get<1>(report) == "127.0.0.1";
          }) >= 1);
    // The invited camera's RTP reaches the channel's stream as PS bytes.
    const auto stream = anet::vision::media::PsStreamHub::Instance().Current(channelId);
    REQUIRE(stream);
    MediaSender sender(listening.media, udpMedia);
    sender.Send(Rtp(1, static_cast<uint32_t>(std::stoul(Ssrc(invite)))));
    std::uint8_t bytes[16];
    CHECK(stream->Read(bytes, sizeof(bytes), std::chrono::seconds(2)) == 8);
    CHECK(bytes[0] == 0xba);
}
TEST_CASE("Managed GB rejects unlisted devices even in compatibility mode", "[gb28181][gb-managed]") {
    Root root;
    Listening listening;
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const int port = listening.sip;
    service.Execute({{"action", "saveDevice"}, {"id", deviceId}, {"allowUnauthenticated", true}});
    Camera camera(port);
    camera.Send(Packet("REGISTER", "", "", "34020000001110000009"));
    CHECK(camera.Read().status == 403);
    camera.Send(Packet("REGISTER"));
    CHECK(camera.Read().status == 200);
    CHECK(camera.Read().method == "MESSAGE");
    Camera other(port);
    other.Send(Packet("REGISTER"));
    CHECK(other.Read().status == 403);
}

TEST_CASE("Managed GB restores an established stream after media service loss without reregistering",
          "[gb28181][gb-managed][gb-recovery]") {
    Root root;
    Listening listening;
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const int port = listening.sip;
    service.Execute({{"action", "saveDevice"}, {"id", deviceId}, {"allowUnauthenticated", true}});
    Camera camera(port);
    camera.Send(Packet("REGISTER"));
    REQUIRE(camera.Read().status == 200);
    const auto query = camera.Read();
    const auto start = query.body.find("<SN>") + 4;
    const auto sn    = query.body.substr(start, query.body.find("</SN>") - start);
    camera.Send(Packet("MESSAGE", Catalog(sn, channelId)));
    REQUIRE(camera.Read().status == 200);
    auto accept = [&](const gb::Message& invite) {
        REQUIRE(invite.method == "INVITE");
        const std::string sdp =
            "v=0\r\nm=video 19002 TCP/RTP/AVP 96\r\na=rtpmap:96 PS/90000\r\na=sendonly\r\n";
        auto answer = gb::Response(invite, 200, "Content-Type: application/sdp\r\n");
        answer.replace(answer.find("Content-Length: 0"), 17, "Content-Length: " + std::to_string(sdp.size()));
        camera.Send(answer + sdp);
        CHECK(camera.Read().method == "ACK");
    };
    auto waitState = [&](const std::string& expected, int seconds) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
        while (std::chrono::steady_clock::now() < deadline) {
            service.Ensure(channelId);
            const auto state     = service.Execute({{"action", "list"}});
            const auto& channels = state["devices"][0]["channels"];
            if (!channels.empty() && channels[0]["state"] == expected)
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    };
    service.Ensure(channelId);
    const auto initialInvite = camera.Read();
    accept(initialInvite);
    {
        MediaSender sender(listening.media, false);
        sender.Send(Rtp(1, static_cast<uint32_t>(std::stoul(Ssrc(initialInvite)))));
        REQUIRE(waitState("receiving", 6));
    }
    // The camera falls silent: the stream times out, ends with BYE and is
    // invited again on the same registration.
    REQUIRE(waitState("stream_failed", 30));
    CHECK(service.Execute({{"action", "list"}})["devices"][0]["online"] == true);
    auto recovered = camera.Read(15);
    if (recovered.method == "BYE")
        recovered = camera.Read(15);
    REQUIRE(recovered.method == "INVITE");
    CHECK(recovered.Header("call-id") != initialInvite.Header("call-id"));
    accept(recovered);
    MediaSender sender(listening.media, false);
    sender.Send(Rtp(1, static_cast<uint32_t>(std::stoul(Ssrc(recovered)))));
    CHECK(waitState("receiving", 6));
}

TEST_CASE("Managed GB ends a stream whose reader falls behind and invites it again", "[gb28181][gb-managed]") {
    Root root;
    Listening listening;
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    service.Execute({{"action", "saveDevice"}, {"id", deviceId}, {"allowUnauthenticated", true}});
    Camera camera(listening.sip);
    camera.Send(Packet("REGISTER"));
    REQUIRE(camera.Read().status == 200);
    const auto query = camera.Read();
    const auto start = query.body.find("<SN>") + 4;
    camera.Send(Packet("MESSAGE", Catalog(query.body.substr(start, query.body.find("</SN>") - start), channelId)));
    REQUIRE(camera.Read().status == 200);
    service.Ensure(channelId);
    const auto invite = camera.Read();
    REQUIRE(invite.method == "INVITE");
    const std::string sdp = "v=0\r\nm=video 19002 TCP/RTP/AVP 96\r\na=rtpmap:96 PS/90000\r\na=sendonly\r\n";
    auto answer           = gb::Response(invite, 200, "Content-Type: application/sdp\r\n");
    answer.replace(answer.find("Content-Length: 0"), 17, "Content-Length: " + std::to_string(sdp.size()));
    camera.Send(answer + sdp);
    REQUIRE(camera.Read().method == "ACK");
    // Nobody reads the stream; more than its capacity arrives.
    MediaSender sender(listening.media, false);
    const auto ssrc = static_cast<uint32_t>(std::stoul(Ssrc(invite)));
    // The receiver closes the connection once the stream has ended.
    for (uint16_t sequence = 0; sequence < 80 && sender.TrySend(Rtp(sequence, ssrc, 60000)); ++sequence) {
    }
    const auto bye = camera.Read(10);
    CHECK(bye.method == "BYE");
    CHECK(bye.Header("call-id") == invite.Header("call-id"));
    const auto again = camera.Read(15);
    CHECK(again.method == "INVITE");
    CHECK(again.Header("call-id") != invite.Header("call-id"));
}

TEST_CASE("Managed GB completes mixed paged catalogs but exposes and invites only video",
          "[gb28181][gb-managed]") {
    const bool udp = GENERATE(false, true);
    Root root;
    Listening listening;
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const int port = listening.sip;
    service.Execute({{"action", "saveDevice"}, {"id", deviceId}, {"allowUnauthenticated", true}});
    Camera camera(port, udp);
    auto packet = [&](const std::string& method, const std::string& body, int sequence) {
        auto wire = Packet(method, body);
        if (udp) {
            wire.replace(wire.find("SIP/2.0/TCP"), 11, "SIP/2.0/UDP");
            wire.replace(wire.find("CSeq: 1 "), 8, "CSeq: " + std::to_string(sequence) + " ");
            wire.replace(wire.find("branch=z9hG4bKfixture"), 21,
                         "branch=z9hG4bKcatalog" + std::to_string(sequence));
        }
        camera.Send(wire);
    };
    packet("REGISTER", "", 1);
    REQUIRE(camera.Read().status == 200);
    auto query = camera.Read();
    REQUIRE(query.method == "MESSAGE");
    camera.Send(gb::Response(query, 200));
    const auto start          = query.body.find("<SN>") + 4;
    const auto sn             = query.body.substr(start, query.body.find("</SN>") - start);
    const std::string audioIn = "34020000001360000009", audioOut = "34020000001370000009";
    packet("MESSAGE", Catalog(sn, channelId, 3), 2);
    REQUIRE(camera.Read().status == 200);
    packet("MESSAGE", Catalog(sn, audioIn, 3), 3);
    REQUIRE(camera.Read().status == 200);
    // Duplicate pages must not count twice; the final audio page completes
    // SumNum even though it is never exposed as an addable video channel.
    packet("MESSAGE", Catalog(sn, audioIn, 3), 4);
    REQUIRE(camera.Read().status == 200);
    CHECK_THROWS(
        service.Execute({{"action", "validateChannel"}, {"deviceId", deviceId}, {"channelId", channelId}}));
    packet("MESSAGE", Catalog(sn, audioOut, 3), 5);
    REQUIRE(camera.Read().status == 200);
    auto snapshot               = service.Execute({{"action", "list"}});
    const auto snapshotDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (snapshot["devices"][0]["channels"].size() != 1 &&
           std::chrono::steady_clock::now() < snapshotDeadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        snapshot = service.Execute({{"action", "list"}});
    }
    REQUIRE(snapshot["devices"].size() == 1);
    CHECK(snapshot["devices"][0]["state"] == "registered");
    const auto channels = snapshot["devices"][0]["channels"];
    REQUIRE(channels.size() == 1);
    CHECK(channels[0]["id"] == channelId);
    for (const auto& audio : {audioIn, audioOut}) {
        CHECK_THROWS(
            service.Execute({{"action", "validateChannel"}, {"deviceId", deviceId}, {"channelId", audio}}));
        service.Ensure(audio);  // Includes old saved audio-only camera entries.
    }
    service.Ensure(channelId);
    const auto invite = camera.Read();
    CHECK(invite.method == "INVITE");
    CHECK(gb::User(invite.uri) == channelId);
}

namespace {
std::string UdpPacket(const std::string& method, int sequence, const std::string& body = "",
                      const std::string& extra = "") {
    auto wire = Packet(method, body, extra);
    wire.replace(wire.find("SIP/2.0/TCP"), 11, "SIP/2.0/UDP");
    wire.replace(wire.find("CSeq: 1 "), 8, "CSeq: " + std::to_string(sequence) + " ");
    wire.replace(wire.find("branch=z9hG4bKfixture"), 21, "branch=z9hG4bKudp" + std::to_string(sequence));
    return wire;
}
}  // namespace
TEST_CASE(
    "Managed GB UDP retransmits replies without consuming authentication twice and supports both media "
    "transports",
    "[gb28181][gb-managed][gb-udp]") {
    const bool udpMedia = GENERATE(false, true);
    Root root;
    Listening listening;
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const int port = listening.sip;
    service.Execute({{"action", "saveDevice"},
                     {"id", deviceId},
                     {"username", "auth-account"},
                     {"password", "fixture-password"},
                     {"mediaTransport", udpMedia ? "udp" : "tcp"}});
    Camera camera(port, true);
    const auto first = UdpPacket("REGISTER", 1);
    camera.Send(first);
    const auto challenge = camera.Read();
    REQUIRE(challenge.status == 401);
    CHECK(challenge.Header("via").find(";received=127.0.0.1;rport=") != std::string::npos);
    camera.Send(first);
    CHECK(camera.Read().Header("www-authenticate") == challenge.Header("www-authenticate"));
    const auto authenticated = UdpPacket("REGISTER", 2, "", Authorization(challenge));
    camera.Send(authenticated);
    REQUIRE(camera.Read().status == 200);
    const auto query = camera.Read();
    REQUIRE(query.method == "MESSAGE");
    // Simulate lost successful REGISTER response: same transaction receives 200,
    // but a different transaction cannot reuse the consumed nonce.
    camera.Send(authenticated);
    REQUIRE(camera.Read().status == 200);
    camera.Send(UdpPacket("REGISTER", 3, "", Authorization(challenge)));
    REQUIRE(camera.Read().status == 401);
    camera.Send(gb::Response(query, 200));
    const auto start = query.body.find("<SN>") + 4;
    const auto sn    = query.body.substr(start, query.body.find("</SN>") - start);
    camera.Send(UdpPacket("MESSAGE", 4, Catalog(sn, channelId)));
    REQUIRE(camera.Read().status == 200);
    service.Execute({{"action", "validateChannel"}, {"deviceId", deviceId}, {"channelId", channelId}});
    auto snapshot = service.Execute({{"action", "list"}});
    CHECK(snapshot["udpListening"] == true);
    CHECK(snapshot["tcpListening"] == true);
    service.Ensure(channelId);
    const auto invite = camera.Read();
    REQUIRE(invite.method == "INVITE");
    CHECK(invite.Header("via").find("SIP/2.0/UDP ") == 0);
    CHECK(invite.body.find(udpMedia ? " RTP/AVP 96" : " TCP/RTP/AVP 96") != std::string::npos);
    // Drop INVITE, verify retransmission preserves Call-ID/CSeq/branch/SSRC.
    const auto repeated = camera.Read();
    CHECK(repeated.Header("call-id") == invite.Header("call-id"));
    CHECK(repeated.Header("cseq") == invite.Header("cseq"));
    CHECK(repeated.body == invite.body);
    auto answer           = gb::Response(invite, 200, "Content-Type: application/sdp\r\n");
    const std::string sdp = "v=0\r\nm=video 19002 " + std::string(udpMedia ? "RTP/AVP" : "TCP/RTP/AVP") +
                            " 96\r\na=rtpmap:96 PS/90000\r\na=sendonly\r\n";
    answer.replace(answer.find("Content-Length: 0"), 17, "Content-Length: " + std::to_string(sdp.size()));
    answer += sdp;
    camera.Send(answer);
    CHECK(camera.Read().method == "ACK");
    camera.Send(answer);
    CHECK(camera.Read().method == "ACK");
    // A broken unrelated datagram must not drop the registered camera.
    camera.Send("not sip");
    // The listed state is republished every three seconds.
    std::this_thread::sleep_for(std::chrono::milliseconds(3500));
    CHECK(service.Execute({{"action", "list"}})["devices"][0]["online"] == true);
}

TEST_CASE("Managed GB opens nothing unless the site named its addresses, and reports a port it cannot take",
          "[gb28181][gb-managed][gb-udp]") {
    Root root;
    {
        anet::vision::util::listeners::Configure({});
        anet::vision::service::Gb28181ManagementImpl service;
        service.Init();
        CHECK_THROWS_WITH(service.Execute({{"action", "list"}}), "service_unavailable");
    }
    Listening listening;
    Camera existing(FreePort(), true);
    sockaddr_in endpoint{};
    socklen_t size = sizeof(endpoint);
    REQUIRE(getsockname(existing.fd, reinterpret_cast<sockaddr*>(&endpoint), &size) == 0);
    anet::vision::util::listeners::Set taken;
    taken.gb28181 = anet::vision::util::listeners::Gb28181{
        {"127.0.0.1", ntohs(endpoint.sin_port)}, {"127.0.0.1", static_cast<std::uint16_t>(listening.media)}};
    anet::vision::util::listeners::Configure(taken);
    anet::vision::service::Gb28181ManagementImpl service;
    service.Init();
    const auto state = service.Execute({{"action", "list"}});
    CHECK(state["listening"] == false);
    CHECK(state["error"] == "listen_failed");
    CHECK_THROWS(service.Execute({{"action", "saveDevice"},
                                  {"id", deviceId},
                                  {"allowUnauthenticated", true},
                                  {"mediaTransport", "sctp"}}));
}
