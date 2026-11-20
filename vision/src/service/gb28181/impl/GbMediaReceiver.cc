#include "service/gb28181/impl/GbMediaReceiver.h"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "media/PsStreamHub.h"
#include "service/gb28181/impl/GbRtpReorder.h"

namespace anet::vision::service::gb {
namespace {
    using Clock = std::chrono::steady_clock;

    constexpr auto kFirstPacketDeadline = std::chrono::seconds(5);
    constexpr size_t kMaxFrameBytes     = 65535;

    int Bind(const util::listeners::Address& address, bool udp) {
        const int fd = socket(AF_INET, (udp ? SOCK_DGRAM : SOCK_STREAM) | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0)
            throw std::runtime_error("media_listen_failed");
        int reuse = 1;
        if (!udp)
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in local{};
        local.sin_family = AF_INET;
        local.sin_port   = htons(address.port);
        if (inet_pton(AF_INET, address.ip.c_str(), &local.sin_addr) != 1 ||
            bind(fd, reinterpret_cast<sockaddr*>(&local), sizeof(local)) || (!udp && listen(fd, 16))) {
            close(fd);
            throw std::runtime_error("media_listen_failed");
        }
        if (udp) {
            int size = 4 * 1024 * 1024;
            setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));
        }
        return fd;
    }

}  // namespace

struct MediaReceiver::Impl {
    struct Lease {
        uint32_t source{0};
        bool udp{false};
        std::shared_ptr<media::PsStream> stream;
    };
    struct UdpState {
        uint16_t sourcePort{0};
        RtpReorder reorder;
    };
    struct Connection {
        uint32_t source{0};
        uint32_t ssrc{0};  // 0 until the first packet names the stream.
        Clock::time_point opened{Clock::now()};
        std::string input;
    };

    int udp{-1}, tcp{-1};
    std::atomic<bool> running{false};
    std::thread worker;
    std::mutex leases_mtx;
    std::map<uint32_t, Lease> leases;

    explicit Impl(const util::listeners::Address& address) {
        udp = Bind(address, true);
        try {
            tcp = Bind(address, false);
        } catch (...) {
            close(udp);
            throw;
        }
        running = true;
        try {
            worker = std::thread([this] { Run(); });
        } catch (...) {
            close(udp);
            close(tcp);
            throw;
        }
    }
    ~Impl() {
        running = false;
        if (worker.joinable())
            worker.join();
        close(udp);
        close(tcp);
    }

    std::map<uint32_t, Lease> Snapshot() {
        std::lock_guard<std::mutex> lock(leases_mtx);
        return leases;
    }

    // Checks the lease again under its lock, so nothing reaches a stream
    // once Forget has returned, even from a packet read against an older
    // snapshot.
    void Deliver(uint32_t ssrc, const std::string& packet) {
        size_t offset = 0;
        size_t size   = 0;
        if (!RtpReorder::Payload(packet, offset, size) || size == 0)
            return;
        std::lock_guard<std::mutex> lock(leases_mtx);
        const auto lease = leases.find(ssrc);
        if (lease != leases.end())
            lease->second.stream->Push(reinterpret_cast<const std::uint8_t*>(packet.data()) + offset, size);
    }

    void ReceiveUdp(const std::map<uint32_t, Lease>& current, std::map<uint32_t, UdpState>& states,
                    Clock::time_point now) {
        // Batches stay smaller than the reorder window so a burst cannot
        // overflow it before Pop runs.
        for (int count = 0; count < 32; ++count) {
            char bytes[65536];
            sockaddr_in peer{};
            socklen_t length = sizeof(peer);
            const auto size =
                recvfrom(udp, bytes, sizeof(bytes), 0, reinterpret_cast<sockaddr*>(&peer), &length);
            if (size <= 0)
                break;
            std::string packet(bytes, size);
            uint32_t ssrc;
            uint16_t sequence;
            if (!RtpReorder::Header(packet, ssrc, sequence))
                continue;
            const auto lease = current.find(ssrc);
            if (lease == current.end() || !lease->second.udp || lease->second.source != peer.sin_addr.s_addr)
                continue;
            auto& state = states[ssrc];
            if (state.sourcePort && state.sourcePort != peer.sin_port)
                continue;
            if (state.reorder.Push(std::move(packet), now))
                state.sourcePort = peer.sin_port;
        }
    }

    void Accept(const std::map<uint32_t, Lease>& current, std::map<int, Connection>& connections) {
        sockaddr_in peer{};
        socklen_t length = sizeof(peer);
        const int fd =
            accept4(tcp, reinterpret_cast<sockaddr*>(&peer), &length, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0)
            return;
        bool expected = false;
        for (const auto& item : current)
            if (!item.second.udp && item.second.source == peer.sin_addr.s_addr)
                expected = true;
        if (!expected || connections.size() >= static_cast<size_t>(kMaxTcpConnections)) {
            close(fd);
            return;
        }
        Connection connection;
        connection.source = peer.sin_addr.s_addr;
        connections.emplace(fd, std::move(connection));
    }

    // Reads RFC 4571 frames; returns false when the connection must close.
    bool ReadTcp(int fd, Connection& connection, const std::map<uint32_t, Lease>& current,
                 const std::map<int, Connection>& connections) {
        char bytes[65536];
        const auto count = recv(fd, bytes, sizeof(bytes), 0);
        if (count == 0 || (count < 0 && errno != EAGAIN && errno != EINTR))
            return false;
        if (count > 0)
            connection.input.append(bytes, count);
        while (connection.input.size() >= 2) {
            const auto* p      = reinterpret_cast<const unsigned char*>(connection.input.data());
            const size_t frame = (size_t(p[0]) << 8) | p[1];
            if (frame < 12 || frame > kMaxFrameBytes)
                return false;
            if (connection.input.size() < frame + 2)
                break;
            const std::string packet = connection.input.substr(2, frame);
            connection.input.erase(0, frame + 2);
            uint32_t ssrc;
            uint16_t sequence;
            if (!RtpReorder::Header(packet, ssrc, sequence))
                return false;
            if (!connection.ssrc) {
                const auto lease = current.find(ssrc);
                if (lease == current.end() || lease->second.udp || lease->second.source != connection.source)
                    return false;
                for (const auto& other : connections)
                    if (other.first != fd && other.second.ssrc == ssrc)
                        return false;  // One connection per stream.
                connection.ssrc = ssrc;
            }
            if (ssrc != connection.ssrc || !current.count(connection.ssrc))
                return false;
            Deliver(ssrc, packet);
        }
        return connection.input.size() <= kMaxFrameBytes + 2;
    }

    void Run() {
        std::map<uint32_t, UdpState> states;
        std::map<int, Connection> connections;
        while (running.load()) {
            std::vector<pollfd> polls{{udp, POLLIN, 0}, {tcp, POLLIN, 0}};
            for (const auto& item : connections)
                polls.push_back({item.first, POLLIN, 0});
            if (poll(polls.data(), polls.size(), 10) < 0)
                continue;
            // Taken after the wait, so whatever arrived during it is checked
            // against leases at least as new as itself: a camera that
            // connects the moment it is invited is not turned away.
            const auto current = Snapshot();
            const auto now     = Clock::now();
            for (auto it = states.begin(); it != states.end();)
                it = current.count(it->first) ? std::next(it) : states.erase(it);
            for (auto it = connections.begin(); it != connections.end();) {
                const bool forgotten = it->second.ssrc && !current.count(it->second.ssrc);
                const bool silent    = !it->second.ssrc && now - it->second.opened > kFirstPacketDeadline;
                if (forgotten || silent) {
                    close(it->first);
                    it = connections.erase(it);
                } else
                    ++it;
            }
            if (polls[0].revents & POLLIN)
                ReceiveUdp(current, states, now);
            if (polls[1].revents & POLLIN)
                Accept(current, connections);
            for (size_t index = 2; index < polls.size(); ++index) {
                const int fd = polls[index].fd;
                if (!polls[index].revents)
                    continue;
                auto found = connections.find(fd);
                if (found == connections.end())
                    continue;
                if ((polls[index].revents & (POLLERR | POLLNVAL)) ||
                    !ReadTcp(fd, found->second, current, connections)) {
                    close(fd);
                    connections.erase(found);
                }
            }
            for (auto& item : states)
                for (const auto& packet : item.second.reorder.Pop(Clock::now()))
                    Deliver(item.first, packet);
        }
        for (const auto& item : connections)
            close(item.first);
    }
};

MediaReceiver::MediaReceiver(const util::listeners::Address& address)
    : impl_(std::make_unique<Impl>(address)) {}
MediaReceiver::~MediaReceiver() = default;

void MediaReceiver::Expect(uint32_t ssrc, const std::string& sourceIp, bool udp,
                           std::shared_ptr<media::PsStream> stream) {
    in_addr address{};
    if (!ssrc || !stream || inet_pton(AF_INET, sourceIp.c_str(), &address) != 1)
        throw std::runtime_error("invalid_parameter");
    std::lock_guard<std::mutex> lock(impl_->leases_mtx);
    if (impl_->leases.size() >= 256 || impl_->leases.count(ssrc))
        throw std::runtime_error("busy");
    impl_->leases.emplace(ssrc, Impl::Lease{address.s_addr, udp, std::move(stream)});
}

void MediaReceiver::Forget(uint32_t ssrc) {
    std::lock_guard<std::mutex> lock(impl_->leases_mtx);
    impl_->leases.erase(ssrc);
}

}  // namespace anet::vision::service::gb
