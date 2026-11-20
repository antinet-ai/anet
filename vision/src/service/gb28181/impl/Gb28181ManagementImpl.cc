#include "service/gb28181/impl/Gb28181ManagementImpl.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "media/PsStreamHub.h"
#include "service/detail/ServiceRegistry.h"
#include "service/gb28181/impl/GbConfigStore.h"
#include "service/gb28181/impl/GbMediaReceiver.h"
#include "service/gb28181/impl/GbSipDatagram.h"
#include "service/gb28181/impl/GbSipProtocol.h"
#include "util/Egress.h"
#include "util/Listeners.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/ProcessShutdown.h"

namespace anet::vision::service {
namespace {
    using Json  = nlohmann::json;
    using Clock = std::chrono::steady_clock;
    using Time  = Clock::time_point;
    using namespace std::chrono_literals;
    // A stream nobody reads is ended after this (specs/0044, GBR-5).
    constexpr auto kReaderlessLimit = std::chrono::seconds(30);
    std::string Field(const Json& input, const char* key, const std::string& fallback = "",
                      size_t limit = 256) {
        const auto value = input.value(key, fallback);
        if (value.size() > limit || value.find_first_of("\r\n") != std::string::npos ||
            value.find('\0') != std::string::npos)
            throw std::runtime_error("invalid_parameter");
        return value;
    }
    int Listener(const util::listeners::Address& bound, bool udp = false) {
        const int fd = socket(AF_INET, (udp ? SOCK_DGRAM : SOCK_STREAM) | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0)
            throw std::runtime_error("listen_failed");
        int reuse = 1;
        if (!udp)
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        if (udp && setsockopt(fd, IPPROTO_IP, IP_PKTINFO, &reuse, sizeof(reuse))) {
            close(fd);
            throw std::runtime_error("listen_failed");
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port   = htons(bound.port);
        if (inet_pton(AF_INET, bound.ip.c_str(), &address.sin_addr) != 1 ||
            bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) || (!udp && listen(fd, 32))) {
            close(fd);
            throw std::runtime_error("listen_failed");
        }
        return fd;
    }
    std::string Ip(const sockaddr_in& address) {
        char text[INET_ADDRSTRLEN]{};
        inet_ntop(AF_INET, &address.sin_addr, text, sizeof(text));
        return text;
    }
    int Expires(const gb::Message& message) {
        std::string value  = message.Header("expires");
        const auto contact = message.Header("contact");
        auto position      = contact.find(";expires=");
        if (position != std::string::npos) {
            value = contact.substr(position + 9);
            value = value.substr(0, value.find_first_of("; >,"));
        }
        if (value.empty())
            return 3600;
        if (value.size() > 6 ||
            !std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; }))
            throw std::runtime_error("invalid_sip");
        return std::min(std::stoi(value), 86400);
    }
    std::string CseqMethod(const gb::Message& message) {
        const auto cseq  = message.Header("cseq");
        const auto space = cseq.find(' ');
        return space == std::string::npos ? "" : cseq.substr(space + 1);
    }
}  // namespace

struct Gb28181ManagementImpl::Impl {
    struct Connection {
        std::string peer, local, input, output, device, nonce;
        bool udp{false};
        gb::SipDatagram datagram;
        gb::Message request;
        std::string requestWire;
        int port{0}, failures{0};
        Time seen{Clock::now()}, nonceUntil{};
    };
    struct Device {
        int fd{-1}, catalogTotal{-1};
        Time expires{}, heartbeat{}, catalogDeadline{};
        std::string state{"unregistered"}, error, ip, sn;
        std::map<std::string, gb::Channel> channels, pending;
    };
    struct Stream {
        std::string device, id, ssrc, call, from, to, uri, branch, cseq, ack, state{"idle"}, error;
        Time retry{}, started{}, wanted{}, lastMedia{};
        bool allocated{false}, established{false}, udp{false};
        std::shared_ptr<media::PsStream> ps;
    };
    struct Command {
        Json input;
        std::promise<Json> result;
    };
    // Only the worker owns sockets, device state and configuration. API threads
    // exchange bounded commands/snapshots, never holding a mutex during I/O.
    std::mutex mailbox_mtx_;
    std::deque<std::shared_ptr<Command>> commands_;
    std::set<std::string> demand_;
    Json snapshot_{{"available", false}};
    std::atomic<bool> running_{false};
    std::thread worker_;
    std::unique_ptr<gb::ConfigStore> store_;
    // The site's addresses from the hello; the service starts only with them.
    util::listeners::Gb28181 addresses_;
    Json config_{{"platformId", "34020000002000000001"},
                 {"realm", "3402000000"},
                 {"heartbeatTimeout", 180},
                 {"devices", Json::object()}};
    std::map<int, Connection> connections_;
    std::map<std::string, Device> devices_;
    std::map<std::string, Stream> streams_;
    int listener_{-1}, udpListener_{-1}, sequence_{1};
    std::unique_ptr<gb::MediaReceiver> media_;
    Time nextSnapshot_{};
    std::string serviceError_;

    ~Impl() {
        running_ = false;
        if (worker_.joinable())
            worker_.join();
    }
    std::string SipAddress() const {
        return addresses_.sip.Text();
    }
    bool Online(const Device& device) const {
        return device.fd >= 0 && connections_.count(device.fd) && Clock::now() < device.expires &&
               Clock::now() - device.heartbeat < std::chrono::seconds(config_.value("heartbeatTimeout", 180));
    }
    void SendUdp(const Connection& connection, const std::string& message) {
        sockaddr_in peer{};
        peer.sin_family = AF_INET;
        peer.sin_port   = htons(connection.port);
        inet_pton(AF_INET, connection.peer.c_str(), &peer.sin_addr);
        iovec buffer{const_cast<char*>(message.data()), message.size()};
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(in_pktinfo))]{};
        msghdr header{};
        header.msg_name       = &peer;
        header.msg_namelen    = sizeof(peer);
        header.msg_iov        = &buffer;
        header.msg_iovlen     = 1;
        header.msg_control    = control;
        header.msg_controllen = sizeof(control);
        auto* cmsg            = CMSG_FIRSTHDR(&header);
        cmsg->cmsg_level      = IPPROTO_IP;
        cmsg->cmsg_type       = IP_PKTINFO;
        cmsg->cmsg_len        = CMSG_LEN(sizeof(in_pktinfo));
        auto* info            = reinterpret_cast<in_pktinfo*>(CMSG_DATA(cmsg));
        inet_pton(AF_INET, connection.local.c_str(), &info->ipi_spec_dst);
        sendmsg(udpListener_, &header, MSG_NOSIGNAL);
        // A transient send failure is retried by the transaction or peer timer.
    }
    void Queue(int fd, const std::string& message) {
        if (!connections_.count(fd))
            return;
        auto& connection = connections_.at(fd);
        // A request the platform starts goes to the address the device
        // registered from and counts as a camera connection (GBR-7).
        if (message.rfind("SIP/2.0 ", 0) != 0 &&
            !util::egress::Permit(util::egress::Kind::kCamera, connection.peer))
            return;
        if (connection.udp) {
            const auto parsed = gb::SipDatagram::Parse(message);
            connection.datagram.Sent(parsed, message, Clock::now());
            if (parsed.status && !connection.requestWire.empty())
                connection.datagram.Remember(connection.request, connection.requestWire, message,
                                             Clock::now());
            SendUdp(connection, message);
            return;
        }
        auto& output = connections_.at(fd).output;
        if (output.size() + message.size() > 1024 * 1024)
            throw std::runtime_error("busy");
        output += message;
    }
    std::string Request(int fd, const std::string& method, const std::string& uri, const std::string& from,
                        const std::string& to, const std::string& call, const std::string& cseq,
                        const std::string& branch, const std::string& body = "",
                        const std::string& content = "", const std::string& extra = "") {
        const auto address = SipAddress();
        const bool udp     = connections_.at(fd).udp;
        return method + " " + uri + " SIP/2.0\r\nVia: SIP/2.0/" + (udp ? "UDP " : "TCP ") + address +
               ";branch=" + branch + ";rport\r\nFrom: " + from + "\r\nTo: " + to + "\r\nCall-ID: " + call +
               "\r\nCSeq: " + cseq + " " + method + "\r\nContact: <sip:" + config_.value("platformId", "") +
               "@" + address + (udp ? ";transport=udp>" : ";transport=tcp>") +
               "\r\nMax-Forwards: 70\r\nUser-Agent: AnetVision\r\n" + extra +
               (content.empty() ? "" : "Content-Type: " + content + "\r\n") +
               "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    }
    std::string RemoteUri(int fd, const std::string& id) const {
        const auto& connection = connections_.at(fd);
        return "sip:" + id + "@" + connection.peer + ":" + std::to_string(connection.port);
    }
    std::string From() const {
        return "<sip:" + config_.value("platformId", "") + "@" + config_.value("realm", "") +
               ">;tag=" + gb::RandomHex(8);
    }
    std::string To(const std::string& id) const {
        return "<sip:" + id + "@" + config_.value("realm", "") + ">";
    }
    std::string Sequence() {
        if (++sequence_ >= 1000000000)
            sequence_ = 1;
        return std::to_string(sequence_);
    }
    void Catalog(const std::string& id) {
        auto& device = devices_.at(id);
        if (!Online(device))
            throw std::runtime_error("device_offline");
        if (!device.sn.empty() && Clock::now() < device.catalogDeadline)
            throw std::runtime_error("busy");
        device.sn = Sequence();
        device.pending.clear();
        device.catalogTotal    = -1;
        device.catalogDeadline = Clock::now() + 15s;
        device.state           = "catalog_query";
        device.error.clear();
        Queue(device.fd, Request(device.fd, "MESSAGE", RemoteUri(device.fd, id), From(), To(id),
                                 gb::RandomHex(), device.sn, "z9hG4bK" + gb::RandomHex(8),
                                 gb::CatalogQuery(id, device.sn), "Application/MANSCDP+xml"));
    }
    void StopStream(Stream& stream, bool sendBye = true) {
        if (media_ && !stream.ssrc.empty())
            media_->Forget(std::stoul(stream.ssrc));
        media::PsStreamHub::Instance().Finish(stream.id, stream.ps);
        stream.ps.reset();
        const auto device = devices_.find(stream.device);
        if (sendBye && device != devices_.end() && connections_.count(device->second.fd) &&
            !stream.call.empty()) {
            try {
                auto fd = device->second.fd;
                if (stream.established)
                    Queue(fd, Request(fd, "BYE", stream.uri, stream.from, stream.to, stream.call, Sequence(),
                                      "z9hG4bK" + gb::RandomHex(8)));
                else if (stream.allocated)
                    Queue(fd, Request(fd, "CANCEL", stream.uri, stream.from, stream.to, stream.call,
                                      stream.cseq, stream.branch));
            } catch (...) {
                // A full signaling queue or failed socket must not prevent media
                // lease cleanup when a device goes offline or changes transport.
            }
        }
        stream.allocated   = false;
        stream.established = false;
        stream.ack.clear();
        stream.call.clear();
        stream.retry = Clock::now() + 10s;
    }
    void Drop(int fd) {
        auto found = connections_.find(fd);
        if (found == connections_.end())
            return;
        const auto id = found->second.device;
        if (!found->second.udp)
            close(fd);
        connections_.erase(found);
        if (!id.empty() && devices_.count(id) && devices_.at(id).fd == fd) {
            auto& device = devices_.at(id);
            device.fd    = -1;
            device.state = "offline";
            device.error = "connection_closed";
            device.sn.clear();
            device.pending.clear();
            for (auto& item : streams_)
                if (item.second.device == id) {
                    StopStream(item.second, false);
                    item.second.state = "device_offline";
                }
        }
    }
    void Register(int fd, const gb::Message& message) {
        const auto id    = gb::User(message.Header("from"));
        auto& connection = connections_.at(fd);
        if (!gb::IsId(id) || gb::User(message.uri) != config_.value("platformId", "") ||
            gb::User(message.Header("to")) != id || !config_["devices"].contains(id) ||
            (!connection.device.empty() && connection.device != id)) {
            Queue(fd, gb::Response(message, 403));
            ++connection.failures;
            return;
        }
        auto& device            = devices_[id];
        const auto& credentials = config_["devices"][id];
        if (!credentials.value("allowUnauthenticated", false)) {
            if (Clock::now() >= connection.nonceUntil)
                connection.nonce.clear();
            if (!gb::VerifyDigest(message, credentials.value("username", id), config_.value("realm", ""),
                                  credentials.value("ha1", ""), connection.nonce)) {
                if (!message.Header("authorization").empty()) {
                    ++connection.failures;
                    if (!Online(device)) {
                        device.state = "auth_failed";
                        device.error = "unauthorized";
                    }
                }
                connection.nonce      = gb::RandomHex();
                connection.nonceUntil = Clock::now() + 60s;
                Queue(fd, gb::Response(message, 401,
                                       "WWW-Authenticate: Digest realm=\"" + config_.value("realm", "") +
                                           "\", nonce=\"" + connection.nonce +
                                           "\", algorithm=MD5, qop=\"auth\"\r\n"));
                return;
            }
            connection.nonce.clear();  // Single-use server nonce: rejects both qop and legacy digest replay.
        }
        const int expires = Expires(message);
        if (device.fd >= 0 && device.fd != fd && Online(device)) {
            Queue(fd, gb::Response(message, 403));
            ++connection.failures;
            return;  // No takeover of a live identity.
        }
        const bool newRegistration = !Online(device) || device.fd != fd;
        if (device.fd >= 0 && device.fd != fd)
            Drop(device.fd);
        connection.device   = id;
        connection.failures = 0;
        device.fd           = fd;
        device.ip           = connection.peer;
        device.heartbeat    = Clock::now();
        device.expires      = Clock::now() + std::chrono::seconds(expires);
        Queue(fd, gb::Response(message, 200,
                               "Contact: " + message.Header("contact") +
                                   "\r\nExpires: " + std::to_string(expires) + "\r\n"));
        if (expires == 0) {
            device.state = "unregistered";
            device.fd    = -1;
            connection.device.clear();
            for (auto& item : streams_)
                if (item.second.device == id) {
                    StopStream(item.second, false);
                    item.second.state = "device_offline";
                }
            return;
        }
        if (newRegistration) {
            device.state = "registered";
            device.error.clear();
            device.sn.clear();
            Catalog(id);
        }
    }
    void Incoming(int fd, const gb::Message& message) {
        if (message.method == "REGISTER") {
            if (CseqMethod(message) != "REGISTER")
                throw std::runtime_error("invalid_sip");
            Register(fd, message);
            return;
        }
        auto& connection = connections_.at(fd);
        if (connection.device.empty() || !Online(devices_.at(connection.device))) {
            if (!message.status)
                Queue(fd, gb::Response(message, 403));
            return;
        }
        auto& device = devices_.at(connection.device);
        if (message.status) {
            for (auto& item : streams_) {
                auto& stream = item.second;
                if (stream.device != connection.device || stream.call != message.Header("call-id") ||
                    message.Header("cseq") != stream.cseq + " INVITE" ||
                    message.Header("from") != stream.from ||
                    message.Header("via").find("branch=" + stream.branch) == std::string::npos)
                    continue;
                if (message.status < 200)
                    return;
                if (!stream.ack.empty() && message.status < 300) {
                    Queue(fd, stream.ack);
                    return;
                }
                if (message.status >= 300) {
                    Queue(fd, Request(fd, "ACK", stream.uri, stream.from, message.Header("to"), stream.call,
                                      stream.cseq, stream.branch));
                    stream.error = "invite_rejected_" + std::to_string(message.status);
                    StopStream(stream, false);
                    stream.state = "invite_failed";
                    return;
                }
                stream.to          = message.Header("to");
                const auto contact = gb::Uri(message.Header("contact"));
                if (!contact.empty())
                    stream.uri = contact;
                stream.ack = Request(fd, "ACK", stream.uri, stream.from, stream.to, stream.call, stream.cseq,
                                     "z9hG4bK" + gb::RandomHex(8));
                Queue(fd, stream.ack);
                stream.established = true;
                if (!gb::AcceptsOffer(message.body, stream.udp) || !message.Header("record-route").empty()) {
                    stream.error = "unsupported_transport";
                    StopStream(stream);
                    stream.state = "unsupported_transport";
                    return;
                }
                stream.state = "waiting_media";
                return;
            }
            return;
        }
        if (CseqMethod(message) != message.method)
            throw std::runtime_error("invalid_sip");
        if (message.method == "MESSAGE") {
            const auto xml = gb::ParseXml(message.body);
            if (xml.device != connection.device || gb::User(message.Header("from")) != connection.device) {
                Queue(fd, gb::Response(message, 403));
                return;
            }
            Queue(fd, gb::Response(message, 200));
            if (xml.command == "Keepalive") {
                device.heartbeat = Clock::now();
                return;
            }
            if (xml.command != "Catalog" || xml.sn != device.sn || Clock::now() >= device.catalogDeadline)
                return;
            if (device.catalogTotal >= 0 && device.catalogTotal != xml.total) {
                device.error = "catalog_invalid";
                return;
            }
            device.catalogTotal = xml.total;
            for (const auto& channel : xml.channels)
                device.pending[channel.id] = channel;
            if (device.pending.size() > static_cast<size_t>(xml.total) || device.pending.size() > 1024) {
                device.error = "catalog_invalid";
                return;
            }
            if (device.pending.size() == static_cast<size_t>(xml.total)) {
                // Count/deduplicate every catalog entry before filtering. An NVR
                // includes voice endpoints in SumNum, sometimes on separate pages.
                for (auto it = device.pending.begin(); it != device.pending.end();) {
                    if (gb::IsAudioChannel(it->first))
                        it = device.pending.erase(it);
                    else
                        ++it;
                }
                device.channels = std::move(device.pending);
                device.pending.clear();
                device.sn.clear();
                device.state = "registered";
                device.error.clear();
                for (const auto& channel : device.channels)
                    if (streams_.count(channel.first) && !streams_.at(channel.first).allocated)
                        streams_.at(channel.first).retry = Time{};
            }
        } else if (message.method == "BYE") {
            for (auto& item : streams_) {
                auto& stream = item.second;
                if (stream.device == connection.device && stream.call == message.Header("call-id") &&
                    stream.established && message.Header("from") == stream.to &&
                    message.Header("to") == stream.from) {
                    Queue(fd, gb::Response(message, 200));
                    StopStream(stream, false);
                    stream.state = "device_stopped";
                    return;
                }
            }
            Queue(fd, gb::Response(message, 481));
        } else if (message.method == "OPTIONS")
            Queue(fd, gb::Response(message, 200));
        else if (message.method != "ACK")
            Queue(fd, gb::Response(message, 405));
    }
    std::string Owner(const std::string& channel) const {
        if (gb::IsAudioChannel(channel))
            return "";
        std::string owner;
        for (const auto& item : devices_)
            if (item.second.channels.count(channel)) {
                if (!owner.empty())
                    throw std::runtime_error("duplicate_channel_id");
                owner = item.first;
            }
        return owner;
    }
    void Invite(Stream& stream) {
        if (util::ProcessShutdown::Requested())
            return;
        const auto owner = Owner(stream.id);
        if (owner.empty()) {
            stream.state = "channel_not_found";
            return;
        }
        auto& device = devices_.at(owner);
        if (!Online(device)) {
            stream.state = "device_offline";
            return;
        }
        const auto& channel = device.channels.at(stream.id);
        if (channel.status == "OFF") {
            stream.state = "channel_offline";
            return;
        }
        stream.device = owner;
        stream.udp    = config_["devices"][owner].value("mediaTransport", "tcp") == "udp";
        // Decimal 10-digit live SSRC (leading 0), randomized and unique among
        // this platform's streams, which is how the receiver tells them apart.
        do {
            stream.ssrc = "0" + config_.value("realm", "3402000000").substr(3, 5) +
                          std::to_string(1000 + (std::stoul(gb::RandomHex(4), nullptr, 16) % 9000));
        } while (std::any_of(streams_.begin(), streams_.end(), [&](const auto& other) {
            return &other.second != &stream && other.second.allocated && other.second.ssrc == stream.ssrc;
        }));
        if (!media_)
            throw std::runtime_error("listen_failed");
        stream.ps = media::PsStreamHub::Instance().Begin(stream.id);
        try {
            media_->Expect(std::stoul(stream.ssrc), device.ip, stream.udp, stream.ps);
        } catch (...) {
            media::PsStreamHub::Instance().Finish(stream.id, stream.ps);
            stream.ps.reset();
            throw;
        }
        stream.allocated = true;
        stream.call      = gb::RandomHex();
        stream.from      = From();
        stream.to        = To(stream.id);
        stream.cseq      = Sequence();
        stream.branch    = "z9hG4bK" + gb::RandomHex(8);
        stream.uri       = RemoteUri(device.fd, stream.id);
        stream.started   = Clock::now();
        stream.lastMedia = stream.started;
        stream.state     = "inviting";
        stream.error.clear();
        Queue(device.fd, Request(device.fd, "INVITE", stream.uri, stream.from, stream.to, stream.call,
                                 stream.cseq, stream.branch,
                                 gb::Offer(config_.value("platformId", ""), addresses_.media.ip,
                                           addresses_.media.port, stream.ssrc, stream.udp),
                                 "application/sdp",
                                 "Subject: " + stream.id + ":" + stream.ssrc + "," +
                                     config_.value("platformId", "") + ":0\r\n"));
    }
    void PublishSnapshot() {
        Json snapshot            = config_;
        snapshot["available"]    = true;
        snapshot["listening"]    = listener_ >= 0 && udpListener_ >= 0;
        snapshot["tcpListening"] = listener_ >= 0;
        snapshot["udpListening"] = udpListener_ >= 0;
        snapshot["error"]        = serviceError_;
        snapshot["sipAddress"]   = addresses_.sip.Text();
        snapshot["mediaAddress"] = addresses_.media.Text();
        snapshot["devices"]      = Json::array();
        for (const auto& item : config_["devices"].items()) {
            Json row = item.value();
            row.erase("ha1");
            row["hasPassword"]    = !item.value().value("ha1", "").empty();
            row["id"]             = item.key();
            const auto& device    = devices_[item.key()];
            row["online"]         = Online(device);
            row["state"]          = device.state;
            row["error"]          = device.error;
            row["ip"]             = device.ip;
            row["mediaTransport"] = item.value().value("mediaTransport", "tcp");
            row["sipTransport"] =
                connections_.count(device.fd) ? (connections_.at(device.fd).udp ? "udp" : "tcp") : "";
            row["channels"] = Json::array();
            for (const auto& channel : device.channels) {
                Json c{{"id", channel.first},
                       {"name", channel.second.name},
                       {"status", channel.second.status},
                       {"state", "idle"},
                       {"error", ""}};
                if (streams_.count(channel.first)) {
                    c["state"] = streams_.at(channel.first).state;
                    c["error"] = streams_.at(channel.first).error;
                }
                try {
                    Owner(channel.first);
                } catch (...) {
                    c["error"] = "duplicate_channel_id";
                }
                row["channels"].push_back(c);
            }
            snapshot["devices"].push_back(row);
        }
        std::lock_guard<std::mutex> lock(mailbox_mtx_);
        snapshot_ = std::move(snapshot);
    }
    Json Apply(const Json& request) {
        const auto action = Field(request, "action");
        if (action == "savePlatform") {
            // Where GB28181 listens is the site's choice, made through the
            // service (specs/0044, GBR-2); the console sets identity only.
            for (const auto* key : {"enabled", "sipPort", "address", "mediaPort"})
                if (request.contains(key))
                    throw std::runtime_error("listeners_set_by_site");
            auto candidate          = config_;
            candidate["platformId"] = Field(request, "platformId", config_["platformId"]);
            candidate["realm"]      = Field(request, "realm", config_["realm"]);
            candidate["heartbeatTimeout"] =
                request.value("heartbeatTimeout", config_.value("heartbeatTimeout", 180));
            const auto realm    = candidate["realm"].get<std::string>();
            const int heartbeat = candidate["heartbeatTimeout"];
            if (!gb::IsId(candidate["platformId"]) || realm.size() != 10 ||
                !std::all_of(realm.begin(), realm.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
                heartbeat < 15 || heartbeat > 3600)
                throw std::runtime_error("invalid_parameter");
            if (candidate["realm"] != config_["realm"] && !config_["devices"].empty())
                throw std::runtime_error("realm_in_use");
            store_->Save(candidate);
            // Identity changes invalidate existing dialogs.
            while (!connections_.empty())
                Drop(connections_.begin()->first);
            config_ = std::move(candidate);
            serviceError_.clear();
        } else if (action == "saveDevice") {
            const auto id = Field(request, "id");
            if (!gb::IsId(id))
                throw std::runtime_error("invalid_parameter");
            auto candidate = config_;
            Json entry     = candidate["devices"].value(
                id, Json{{"username", id}, {"ha1", ""}, {"allowUnauthenticated", false}});
            const auto username = Field(request, "username", entry.value("username", id));
            if (username.empty() ||
                username.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-@") !=
                    std::string::npos)
                throw std::runtime_error("invalid_parameter");
            if (username != entry.value("username", id))
                entry["ha1"] = "";
            entry["username"] = username;
            const auto mediaTransport =
                Field(request, "mediaTransport", entry.value("mediaTransport", "tcp"));
            if (mediaTransport != "tcp" && mediaTransport != "udp")
                throw std::runtime_error("invalid_parameter");
            entry["mediaTransport"]       = mediaTransport;
            entry["allowUnauthenticated"] = request.value("allowUnauthenticated", false);
            const auto password           = Field(request, "password", "", 256);
            if (!password.empty())
                entry["ha1"] = gb::Md5(username + ":" + config_.value("realm", "") + ":" + password);
            if (!entry.value("allowUnauthenticated", false) && entry.value("ha1", "").empty())
                throw std::runtime_error("password_required");
            if (!candidate["devices"].contains(id) && candidate["devices"].size() >= 128)
                throw std::runtime_error("device_limit");
            candidate["devices"][id] = entry;
            store_->Save(candidate);
            config_      = std::move(candidate);
            auto& device = devices_[id];
            if (device.fd >= 0)
                Drop(device.fd);
            device.state = "unregistered";
            device.error.clear();
            device.channels.clear();
        } else if (action == "removeDevice") {
            const auto id  = Field(request, "id");
            auto candidate = config_;
            candidate["devices"].erase(id);
            store_->Save(candidate);
            config_ = std::move(candidate);
            if (devices_.count(id)) {
                if (devices_.at(id).fd >= 0)
                    Drop(devices_.at(id).fd);
                devices_.erase(id);
            }
        } else if (action == "catalog")
            Catalog(Field(request, "id"));
        else if (action == "validateChannel") {
            const auto id    = Field(request, "channelId");
            const auto owner = Owner(id);
            if (owner.empty() || owner != Field(request, "deviceId"))
                throw std::runtime_error("channel_not_found");
            if (!Online(devices_.at(owner)))
                throw std::runtime_error("device_offline");
            return {{"name", devices_.at(owner).channels.at(id).name}};
        } else
            throw std::runtime_error("invalid_parameter");
        PublishSnapshot();
        return {{"saved", true}};
    }
    void Tick() {
        std::deque<std::shared_ptr<Command>> commands;
        std::set<std::string> demand;
        {
            std::lock_guard<std::mutex> lock(mailbox_mtx_);
            commands.swap(commands_);
            demand.swap(demand_);
        }
        for (const auto& command : commands) {
            try {
                command->result.set_value(Apply(command->input));
            } catch (...) {
                command->result.set_exception(std::current_exception());
            }
        }
        const auto now = Clock::now();
        for (auto it = connections_.begin(); it != connections_.end();) {
            auto& connection = it->second;
            const int id     = it->first;
            ++it;
            if (!connection.udp)
                continue;
            if (connection.failures >= 5 || (connection.device.empty() && now - connection.seen > 32s)) {
                Drop(id);
                continue;
            }
            for (const auto& wire : connection.datagram.Due(now))
                SendUdp(connection, wire);
        }
        for (const auto& id : demand) {
            if (streams_.size() < 256 || streams_.count(id)) {
                auto& stream  = streams_[id];
                stream.id     = id;
                stream.wanted = now;
            }
        }
        for (auto& item : devices_) {
            auto& device = item.second;
            if (device.fd >= 0 && !Online(device)) {
                const auto fd = device.fd;
                Drop(fd);
                device.error = "registration_or_heartbeat_timeout";
            }
            if (!device.sn.empty() && now >= device.catalogDeadline) {
                device.sn.clear();
                device.pending.clear();
                device.state = "catalog_failed";
                device.error = "catalog_timeout";
            }
        }
        // At most one new INVITE per tick, so a site with many channels does
        // not start them all in one burst.
        bool attempted = false;
        for (auto it = streams_.begin(); it != streams_.end();) {
            auto& stream = it->second;
            if (stream.allocated) {
                try {
                    if (Owner(stream.id) != stream.device)
                        throw std::runtime_error("channel_not_found");
                } catch (const std::exception& error) {
                    stream.error = error.what();
                    StopStream(stream);
                    stream.state = "stream_failed";
                }
            }
            const auto readerless = stream.ps ? stream.ps->ReaderlessSince() : std::nullopt;
            if (now - stream.wanted > 120s ||
                (stream.established && readerless && now - *readerless > kReaderlessLimit)) {
                StopStream(stream);
                it = streams_.erase(it);
                continue;
            }
            if (stream.ps) {
                if (const auto last = stream.ps->LastPush(); last && stream.established) {
                    stream.lastMedia = *last;
                    stream.state     = "receiving";
                    stream.error.clear();
                }
                // A reader that falls behind ends the stream whole; it is
                // invited again rather than trimmed (GBR-5).
                if (stream.ps->Overflowed()) {
                    stream.error = "reader_behind";
                    StopStream(stream);
                    stream.state = "stream_failed";
                    stream.retry = now;
                }
            }
            if (stream.allocated && ((stream.state == "inviting" && now - stream.started > 15s) ||
                                     (stream.established && now - stream.lastMedia > 20s))) {
                stream.error = stream.established ? "media_timeout" : "invite_timeout";
                StopStream(stream);
                stream.state = "stream_failed";
            }
            if (!stream.allocated && now >= stream.retry && !attempted &&
                !util::ProcessShutdown::Requested()) {
                attempted    = true;
                stream.retry = now + 10s;
                try {
                    Invite(stream);
                } catch (const std::exception& error) {
                    stream.error = error.what();
                    stream.state = "stream_failed";
                }
            }
            ++it;
        }
        if (now >= nextSnapshot_) {
            nextSnapshot_ = now + 3s;
            PublishSnapshot();
        }
    }
    void ReceiveUdp() {
        for (int count = 0; count < 32; ++count) {
            char bytes[65536];
            sockaddr_in peer{};
            alignas(cmsghdr) char control[CMSG_SPACE(sizeof(in_pktinfo))]{};
            iovec buffer{bytes, sizeof(bytes)};
            msghdr header{};
            header.msg_name       = &peer;
            header.msg_namelen    = sizeof(peer);
            header.msg_iov        = &buffer;
            header.msg_iovlen     = 1;
            header.msg_control    = control;
            header.msg_controllen = sizeof(control);
            const auto size       = recvmsg(udpListener_, &header, 0);
            if (size < 0)
                break;
            if (!size || (header.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
                continue;
            std::string local;
            for (auto* cmsg = CMSG_FIRSTHDR(&header); cmsg; cmsg = CMSG_NXTHDR(&header, cmsg)) {
                if (cmsg->cmsg_level == IPPROTO_IP && cmsg->cmsg_type == IP_PKTINFO) {
                    sockaddr_in address{};
                    address.sin_addr = reinterpret_cast<in_pktinfo*>(CMSG_DATA(cmsg))->ipi_addr;
                    local            = Ip(address);
                }
            }
            if (local.empty())
                continue;
            const auto ip = Ip(peer);
            int id        = -1;
            try {
                const std::string wire(bytes, size);
                auto message = gb::SipDatagram::Parse(wire);
                for (const auto& item : connections_)
                    if (item.second.udp && item.second.peer == ip &&
                        item.second.port == ntohs(peer.sin_port) && item.second.local == local)
                        id = item.first;
                if (id < 0) {
                    // No peer allocation for unsolicited responses or messages.
                    if (message.method != "REGISTER" ||
                        std::count_if(connections_.begin(), connections_.end(),
                                      [](const auto& entry) { return entry.second.udp; }) >= 128)
                        continue;
                    for (id = 1000000; connections_.count(id); ++id) {
                    }
                    Connection connection;
                    connection.udp   = true;
                    connection.peer  = ip;
                    connection.local = local;
                    connection.port  = ntohs(peer.sin_port);
                    connections_.emplace(id, std::move(connection));
                }
                auto& connection = connections_.at(id);
                if (!message.status) {
                    const auto replay = connection.datagram.Replay(message, wire, Clock::now());
                    if (!replay.empty()) {
                        SendUdp(connection, replay);
                        continue;
                    }
                    gb::SipDatagram::RouteResponse(message, ip, ntohs(peer.sin_port));
                    connection.request     = message;
                    connection.requestWire = wire;
                } else
                    connection.datagram.Received(message);
                Incoming(id, message);
                if (connections_.count(id)) {
                    connections_.at(id).requestWire.clear();
                    connections_.at(id).seen = Clock::now();
                }
            } catch (...) {
                // A bad datagram must not tear down an authenticated camera.
                if (connections_.count(id))
                    connections_.at(id).requestWire.clear();
            }
        }
    }
    void Run() {
        while (running_) {
            try {
                Tick();
                std::vector<pollfd> polls;
                if (listener_ >= 0)
                    polls.push_back({listener_, POLLIN, 0});
                if (udpListener_ >= 0)
                    polls.push_back({udpListener_, POLLIN, 0});
                for (const auto& item : connections_)
                    if (!item.second.udp)
                        polls.push_back(
                            {item.first,
                             static_cast<short>(POLLIN | (item.second.output.empty() ? 0 : POLLOUT)), 0});
                if (poll(polls.data(), polls.size(), 50) < 0)
                    continue;
                for (const auto& item : polls) {
                    if (item.fd == udpListener_) {
                        if (item.revents & POLLIN)
                            ReceiveUdp();
                        continue;
                    }
                    if (item.fd == listener_) {
                        if (!(item.revents & POLLIN))
                            continue;
                        sockaddr_in peer{};
                        socklen_t length = sizeof(peer);
                        const int fd     = accept4(listener_, reinterpret_cast<sockaddr*>(&peer), &length,
                                                   SOCK_NONBLOCK | SOCK_CLOEXEC);
                        if (fd < 0)
                            continue;
                        if (std::count_if(connections_.begin(), connections_.end(),
                                          [](const auto& entry) { return !entry.second.udp; }) >= 64) {
                            close(fd);
                            continue;
                        }
                        sockaddr_in local{};
                        length = sizeof(local);
                        getsockname(fd, reinterpret_cast<sockaddr*>(&local), &length);
                        Connection connection;
                        connection.peer  = Ip(peer);
                        connection.local = Ip(local);
                        connection.port  = ntohs(peer.sin_port);
                        connections_.emplace(fd, std::move(connection));
                        continue;
                    }
                    if (!connections_.count(item.fd))
                        continue;
                    if (item.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                        Drop(item.fd);
                        continue;
                    }
                    auto& connection = connections_.at(item.fd);
                    if (connection.failures >= 5 ||
                        (connection.device.empty() && Clock::now() - connection.seen > 30s)) {
                        Drop(item.fd);
                        continue;
                    }
                    try {
                        if (item.revents & POLLIN) {
                            char buffer[16384];
                            const auto count = recv(item.fd, buffer, sizeof(buffer), 0);
                            if (count == 0 || (count < 0 && errno != EAGAIN && errno != EINTR)) {
                                Drop(item.fd);
                                continue;
                            }
                            if (count > 0) {
                                connection.input.append(buffer, count);
                                connection.seen = Clock::now();
                            }
                        }
                        for (int processed = 0; processed < 16; ++processed) {
                            gb::Message message;
                            if (!gb::Pop(connection.input, message))
                                break;
                            Incoming(item.fd, message);
                        }
                        if (item.revents & POLLOUT) {
                            const auto count = send(item.fd, connection.output.data(),
                                                    connection.output.size(), MSG_NOSIGNAL);
                            if (count > 0)
                                connection.output.erase(0, count);
                            else if (count < 0 && errno != EAGAIN && errno != EINTR) {
                                Drop(item.fd);
                                continue;
                            }
                        }
                    } catch (...) {
                        const auto id = connection.device;
                        Drop(item.fd);
                        if (!id.empty() && devices_.count(id))
                            devices_.at(id).error = "invalid_sip";
                    }
                }
            } catch (...) {
                serviceError_ = "service_error";
                PublishSnapshot();
            }
        }
        while (!connections_.empty())
            Drop(connections_.begin()->first);
        for (auto& item : streams_)
            StopStream(item.second, false);
        media_.reset();
        if (listener_ >= 0) {
            close(listener_);
            listener_ = -1;
        }
        if (udpListener_ >= 0) {
            close(udpListener_);
            udpListener_ = -1;
        }
        std::deque<std::shared_ptr<Command>> pending;
        {
            std::lock_guard<std::mutex> lock(mailbox_mtx_);
            pending.swap(commands_);
        }
        for (auto& command : pending)
            command->result.set_exception(std::make_exception_ptr(std::runtime_error("service_unavailable")));
    }
};

Gb28181ManagementImpl::Gb28181ManagementImpl() : impl_(std::make_unique<Impl>()) {}
Gb28181ManagementImpl::~Gb28181ManagementImpl() = default;
void Gb28181ManagementImpl::Init() {
    auto& state          = *impl_;
    const auto addresses = util::listeners::Gb28181Addresses();
    if (!addresses) {
        LOG_INFO("{}", "GB28181 is not switched on by the site; it opens no port");
        return;
    }
    state.addresses_  = *addresses;
    state.store_      = std::make_unique<gb::ConfigStore>(path::GetCfgPath("gb28181"));
    const auto config = state.store_->Load();
    if (!config.empty()) {
        if (!config.is_object() || !config.contains("devices") || !config["devices"].is_object() ||
            config["devices"].size() > 128)
            throw std::runtime_error("storage_error");
        state.config_ = config;
    }
    for (const auto& item : state.config_["devices"].items())
        state.devices_.emplace(item.key(), Impl::Device{});
    try {
        state.listener_    = Listener(state.addresses_.sip);
        state.udpListener_ = Listener(state.addresses_.sip, true);
        state.media_       = std::make_unique<gb::MediaReceiver>(state.addresses_.media);
    } catch (const std::exception& error) {
        if (state.listener_ >= 0)
            close(state.listener_);
        if (state.udpListener_ >= 0)
            close(state.udpListener_);
        state.listener_    = -1;
        state.udpListener_ = -1;
        state.media_.reset();
        state.serviceError_ = "listen_failed";
        LOG_ERRO("GB28181 cannot listen on SIP {} and media {}: {}", state.addresses_.sip.Text(),
                 state.addresses_.media.Text(), error.what());
    }
    state.PublishSnapshot();
    state.running_ = true;
    state.worker_  = std::thread([&state] { state.Run(); });
}
Json Gb28181ManagementImpl::Execute(const Json& request) {
    auto& state = *impl_;
    if (!state.running_)
        throw std::runtime_error("service_unavailable");
    if (request.value("action", "list") == "list") {
        std::lock_guard<std::mutex> lock(state.mailbox_mtx_);
        return state.snapshot_;
    }
    auto command   = std::make_shared<Impl::Command>();
    command->input = request;
    auto result    = command->result.get_future();
    {
        std::lock_guard<std::mutex> lock(state.mailbox_mtx_);
        if (state.commands_.size() >= 8)
            throw std::runtime_error("busy");
        state.commands_.push_back(command);
    }
    // Do not return an ambiguous timeout while a configuration mutation can still execute.
    return result.get();
}
void Gb28181ManagementImpl::Ensure(const std::string& channelId) {
    if (!impl_->running_ || util::ProcessShutdown::Requested() || !gb::IsId(channelId) ||
        gb::IsAudioChannel(channelId))
        return;
    std::lock_guard<std::mutex> lock(impl_->mailbox_mtx_);
    if (impl_->demand_.size() < 256)
        impl_->demand_.insert(channelId);
}
}  // namespace anet::vision::service
