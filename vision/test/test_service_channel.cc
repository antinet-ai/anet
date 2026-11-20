#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catch_amalgamated.hpp"
#include "cryptopp/sha.h"
#include "network/channel/ChannelFrames.h"
#include "network/channel/ProcessIdentity.h"
#include "network/channel/ServiceChannel.h"
#include "nlohmann/json.hpp"
#include "support/HandedModelFixture.h"
#include "support/ScopedPathOverride.h"
#include "support/ServiceChannelRequest.h"
#include "util/HandedModels.h"
#include "util/LiveFlvHub.h"
#include "util/SealedMedia.h"

using namespace anet::vision;
using namespace anet::vision::network::channel;
using Json = nlohmann::json;

namespace {

constexpr PacketLimits kTestLimits{1ULL << 27, 4};
constexpr const char* kEchoRoute    = "/gtw/vision/echo";
constexpr const char* kSlowRoute    = "/gtw/vision/slow";
constexpr const char* kMissingRoute = "/gtw/vision/missing";
constexpr const char* kModelsRoute  = "/gtw/vision/handed-models";
constexpr const char* kExportRoute  = "/gtw/vision/export";
constexpr std::uint64_t kPieceBytes = 64 * 1024;

class SocketPair {
public:
    SocketPair() {
        int ends[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends) == 0);
        service_ = ends[0];
        worker_  = ends[1];
        timeval timeout{};
        timeout.tv_sec = 10;
        REQUIRE(setsockopt(service_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
        REQUIRE(setsockopt(worker_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0);
    }
    ~SocketPair() {
        CloseService();
        CloseWorker();
    }
    SocketPair(const SocketPair&)            = delete;
    SocketPair& operator=(const SocketPair&) = delete;

    [[nodiscard]] int Service() const {
        return service_;
    }
    [[nodiscard]] int Worker() const {
        return worker_;
    }
    void CloseService() {
        if (service_ >= 0) {
            close(service_);
            service_ = -1;
        }
    }
    void CloseWorker() {
        if (worker_ >= 0) {
            close(worker_);
            worker_ = -1;
        }
    }

private:
    int service_{-1};
    int worker_{-1};
};

std::string Frame(std::uint64_t request, std::uint8_t kind, std::string_view payload,
                  std::uint8_t reserved = 0, std::optional<std::uint32_t> stated_length = std::nullopt) {
    std::string frame(kFrameHeaderBytes, '\0');
    for (int index = 0; index < 8; ++index) {
        frame[index] = static_cast<char>(request >> (8 * index));
    }
    frame[8]                   = static_cast<char>(kind);
    frame[10]                  = static_cast<char>(reserved);
    const std::uint32_t length = stated_length.value_or(static_cast<std::uint32_t>(payload.size()));
    for (int index = 0; index < 4; ++index) {
        frame[12 + index] = static_cast<char>(length >> (8 * index));
    }
    frame.append(payload);
    return frame;
}

void Send(int fd, std::uint64_t request, const Json& message, std::vector<std::string> parts = {}) {
    Packet packet;
    packet.request = request;
    packet.message = message.dump();
    packet.parts   = std::move(parts);
    WriteAll(fd, EncodePacket(packet));
}

/// Sends a packet with descriptors attached to its first byte, as the
/// service hands over a model's sealed copies.
void SendWithDescriptors(int fd, std::uint64_t request, const Json& message,
                         const std::vector<int>& descriptors) {
    Packet packet;
    packet.request     = request;
    packet.message     = message.dump();
    const auto encoded = EncodePacket(packet);
    const auto payload = sizeof(int) * descriptors.size();
    std::vector<char> control(CMSG_SPACE(payload));
    iovec data{const_cast<char*>(encoded.data()), encoded.size()};
    msghdr header{};
    header.msg_iov             = &data;
    header.msg_iovlen          = 1;
    header.msg_control         = control.data();
    header.msg_controllen      = control.size();
    auto* control_header       = CMSG_FIRSTHDR(&header);
    control_header->cmsg_level = SOL_SOCKET;
    control_header->cmsg_type  = SCM_RIGHTS;
    control_header->cmsg_len   = CMSG_LEN(payload);
    std::memcpy(CMSG_DATA(control_header), descriptors.data(), payload);
    const auto sent = sendmsg(fd, &header, 0);
    REQUIRE(sent >= 0);
    WriteAll(fd, std::string_view(encoded).substr(static_cast<std::size_t>(sent)));
}

Json ModelMessage(const util::HandedModel& model) {
    return {{"type", "model"},
            {"role", model.role},
            {"digest", model.digest},
            {"version", model.version},
            {"signer", model.signer}};
}

Json ModelFileMessage(const util::HandedFile& file) {
    return {{"type", "model_file"}, {"name", file.name}, {"bytes", file.bytes}};
}

/// Hands over each model as the service does, then ends the handover.
void HandOver(int service_fd, const std::vector<util::HandedModel>& models) {
    for (const auto& model : models) {
        Send(service_fd, 0, ModelMessage(model));
        SendWithDescriptors(service_fd, 0, ModelFileMessage(model.config), {model.config.fd});
        SendWithDescriptors(service_fd, 0, ModelFileMessage(model.model), {model.model.fd});
        for (const auto& other : model.others) {
            SendWithDescriptors(service_fd, 0, ModelFileMessage(other), {other.fd});
        }
    }
    Send(service_fd, 0, Json{{"type", "models_end"}});
}

void CloseHanded(std::vector<util::HandedModel>& models) {
    for (auto& model : models) {
        for (auto* file : {&model.config, &model.model}) {
            if (file->fd >= 0) {
                close(file->fd);
                file->fd = -1;
            }
        }
    }
}

Packet Receive(int fd) {
    Packet packet;
    REQUIRE(ReadPacket(fd, kTestLimits, packet) == ReadStatus::kPacket);
    return packet;
}

std::map<std::uint64_t, Packet> ReceiveFor(int fd, const std::set<std::uint64_t>& requests) {
    std::map<std::uint64_t, Packet> received;
    while (received.size() < requests.size()) {
        auto packet = Receive(fd);
        REQUIRE(requests.count(packet.request) == 1);
        REQUIRE(received.count(packet.request) == 0);
        const auto request = packet.request;
        received.emplace(request, std::move(packet));
    }
    return received;
}

Json Request(const std::string& route) {
    return {{"type", "request"},   {"route", route},
            {"method", "post"},    {"caller", {{"id", test::kServiceCallerPseudonym}, {"kind", "person"}}},
            {"body_type", "json"}, {"content_type", "application/json"},
            {"upload", nullptr}};
}

Json Hello(std::uint32_t process_id, std::uint64_t creation_stamp, std::uint64_t piece_bytes = kPieceBytes) {
    return {{"type", "hello"},
            {"version", kProtocolVersion},
            {"service", {{"process_id", process_id}, {"creation_stamp", creation_stamp}}},
            {"piece_bytes", piece_bytes},
            {"egress", Json::array()},
            {"discovery_interface", nullptr},
            {"listeners", {{"gb28181", nullptr}, {"responder_interface", nullptr}}},
            {"openvino_device", "cpu"},
            {"secret_key", std::string(64, 'a')},
            // The hex of the media key test_main installs, so a forked worker
            // opens what the test sealed.
            {"media_key",
             [] {
                 std::string hex;
                 for (int index = 0; index < 32; ++index)
                     hex += "6d";
                 return hex;
             }()},
            {"retention_days", 30}};
}

std::string Sha256Hex(std::string_view bytes) {
    CryptoPP::SHA256 hash;
    std::array<CryptoPP::byte, CryptoPP::SHA256::DIGESTSIZE> digest{};
    hash.CalculateDigest(digest.data(), reinterpret_cast<const CryptoPP::byte*>(bytes.data()), bytes.size());
    std::string text;
    for (const auto byte : digest) {
        constexpr char kDigits[] = "0123456789abcdef";
        text.push_back(kDigits[byte >> 4]);
        text.push_back(kDigits[byte & 0x0f]);
    }
    return text;
}

std::string ExportPath() {
    return (std::filesystem::temp_directory_path() / ("anet_vision_export_" + std::to_string(getpid())))
        .string();
}

std::uint64_t OwnCreationStamp() {
    const auto stamp = ReadCreationStamp(getpid());
    REQUIRE(stamp.has_value());
    return *stamp;
}

class ScriptedDispatcher final : public IRequestDispatcher {
public:
    bool SupportsRoute(const std::string& uri) override {
        return uri == kEchoRoute || uri == kSlowRoute || uri == kModelsRoute || uri == kExportRoute;
    }
    RequestAdmission InspectRequest(RequestDispatchContext& /*context*/,
                                    bool /*require_known_route*/) override {
        return RequestAdmission::kAllowed;
    }
    bool DispatchRequest(const RequestDispatchContext& context, const std::string& body,
                         std::string& response) override {
        RequestDispatchResponse full;
        const bool admitted = DispatchRequestResponse(context, body, full);
        response            = full.body;
        return admitted;
    }
    bool DispatchRequestResponse(const RequestDispatchContext& context, const std::string& body,
                                 RequestDispatchResponse& response) override {
        if (context.uri == kEchoRoute) {
            response.body = Json{
                {"principal", context.principal},
                {"serviceChannel", context.transport == RequestTransport::kServiceChannel},
                {"method", context.http_method},
                {"body", body}}.dump();
            return true;
        }
        if (context.uri == kModelsRoute) {
            Json models = Json::array();
            for (const auto& model : util::HandedModels::Current()->All()) {
                models.push_back({{"code", model.algorithm_code},
                                  {"digest", model.digest},
                                  {"config_path", model.config.Path()},
                                  {"model_path", model.model.Path()},
                                  {"config", util::ReadHandedConfig(model)}});
            }
            response.body = models.dump();
            return true;
        }
        if (context.uri == kExportRoute) {
            std::ofstream(ExportPath()) << std::string(10 * kPieceBytes, 'e');
            response.file_path              = ExportPath();
            response.file_name              = "export.bin";
            response.delete_file_after_send = true;
            return true;
        }
        if (context.uri == kSlowRoute) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            response.body = R"({"resCode":1})";
            return true;
        }
        response.body = R"({"resCode":0})";
        return false;
    }
};

// Live views as the application gives them to the channel (specs/0043): the
// camera's name picks the answer, and a started view feeds its hub with a
// header and then tags, a keyframe every third, until its last reader leaves.
class ScriptedLiveViews : public network::channel::ILiveViews {
public:
    ~ScriptedLiveViews() override {
        for (auto& [key, feeder] : feeders_) {
            feeder.running->store(false);
            feeder.thread.join();
        }
    }

    network::channel::LiveStart Watch(const std::string& channel, const std::string& algorithm,
                                      const std::shared_ptr<LiveFlvReader>& reader,
                                      std::string& failure) override {
        if (channel == "missing") {
            return network::channel::LiveStart::kUnknown;
        }
        if (channel == "busy") {
            return network::channel::LiveStart::kBusy;
        }
        if (channel == "broken") {
            failure = "DemuxNoData";
            return network::channel::LiveStart::kFailed;
        }
        const auto tag_bytes = channel == "flood" ? std::size_t{256 * 1024} : std::size_t{16};
        std::lock_guard<std::mutex> lock(mutex_);
        auto& feeder = feeders_[channel + "/" + algorithm];
        if (!feeder.hub) {
            feeder.hub     = std::make_shared<LiveFlvHub>();
            feeder.running = std::make_shared<std::atomic<bool>>(true);
            feeder.thread  = std::thread([hub = feeder.hub, running = feeder.running, tag_bytes]() {
                const std::string header = "HDR";
                hub->Write(reinterpret_cast<const std::uint8_t*>(header.data()), header.size());
                hub->HeaderWritten();
                for (std::uint64_t index = 0; running->load(); ++index) {
                    hub->BeginPacket(index % 3 == 0);
                    std::string tag = "tag-" + std::to_string(index) + ";";
                    tag.resize(std::max(tag.size(), tag_bytes), '.');
                    hub->Write(reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size());
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
        }
        feeder.hub->Subscribe(reader);
        return network::channel::LiveStart::kStarted;
    }

    void Unwatch(const std::string& channel, const std::string& algorithm,
                 const std::shared_ptr<LiveFlvReader>& reader) override {
        std::lock_guard<std::mutex> lock(mutex_);
        feeders_.at(channel + "/" + algorithm).hub->Unsubscribe(reader);
        reader->End(LiveEnd::kCancelled);
    }

private:
    struct Feeder {
        std::shared_ptr<LiveFlvHub> hub;
        std::shared_ptr<std::atomic<bool>> running;
        std::thread thread;
    };
    std::mutex mutex_;
    std::map<std::string, Feeder> feeders_;
};

[[noreturn]] void RunWorker(int fd, ChannelSettings settings) {
    alarm(30);
    int code = 2;
    try {
        auto channel = ServiceChannel::Attach(fd, settings, []() { std::_Exit(3); });
        util::HandedModels::Install(std::make_shared<const util::HandedModels>(channel->TakeModels()));
        channel->SetLiveViews(std::make_shared<ScriptedLiveViews>());
        channel->ReportReady();
        code = channel->Serve([]() { return std::make_unique<ScriptedDispatcher>(); }) ? 0 : 1;
    } catch (const std::exception&) {
        code = 2;
    }
    std::_Exit(code);
}

class ForkedWorker {
public:
    ForkedWorker(SocketPair& pair, ChannelSettings settings) {
        pid_ = fork();
        REQUIRE(pid_ >= 0);
        if (pid_ == 0) {
            pair.CloseService();
            RunWorker(pair.Worker(), settings);
        }
        pair.CloseWorker();
    }
    ~ForkedWorker() {
        if (pid_ > 0) {
            kill(pid_, SIGKILL);
            waitpid(pid_, nullptr, 0);
        }
    }
    ForkedWorker(const ForkedWorker&)            = delete;
    ForkedWorker& operator=(const ForkedWorker&) = delete;

    [[nodiscard]] pid_t Pid() const {
        return pid_;
    }

    int WaitForExit() {
        int status = 0;
        REQUIRE(waitpid(pid_, &status, 0) == pid_);
        pid_ = -1;
        REQUIRE(WIFEXITED(status));
        return WEXITSTATUS(status);
    }

private:
    pid_t pid_{-1};
};

Json Started(int service_fd, pid_t worker_pid, std::uint64_t piece_bytes = kPieceBytes) {
    Send(service_fd, 0, Hello(static_cast<std::uint32_t>(getpid()), OwnCreationStamp(), piece_bytes));
    const auto started = Receive(service_fd);
    REQUIRE(started.request == 0);
    const auto message = Json::parse(started.message);
    REQUIRE(message["type"] == "started");
    REQUIRE(message["version"] == kProtocolVersion);
    REQUIRE(message["worker"]["process_id"] == static_cast<std::uint32_t>(worker_pid));
    const auto worker_stamp = ReadCreationStamp(worker_pid);
    REQUIRE(worker_stamp.has_value());
    REQUIRE(message["worker"]["creation_stamp"] == *worker_stamp);
    REQUIRE(message["chip"] == std::string(util::kModelChip));
    return message;
}

void Greet(int service_fd, pid_t worker_pid, const std::vector<util::HandedModel>& models = {},
           std::uint64_t piece_bytes = kPieceBytes) {
    Started(service_fd, worker_pid, piece_bytes);
    HandOver(service_fd, models);
    REQUIRE(Json::parse(Receive(service_fd).message) == Json{{"type", "models_accepted"}});
    const auto ready = Receive(service_fd);
    REQUIRE(ready.request == 0);
    REQUIRE(Json::parse(ready.message) == Json{{"type", "ready"}});
}

struct StreamedFile {
    Json start;
    std::string bytes;
    std::size_t pieces{0};
    Json end;
};

/// Takes a file answer as the service does: four pieces of credit after the
/// start, one more for each piece taken. `on_piece` sees each piece's
/// number and may stop granting by returning false.
StreamedFile ReceiveFile(
    int fd, std::uint64_t request,
    const std::function<bool(std::size_t)>& on_piece = [](std::size_t) { return true; }) {
    StreamedFile file;
    auto start = Receive(fd);
    REQUIRE(start.request == request);
    file.start = Json::parse(start.message);
    REQUIRE(file.start["type"] == "answer_start");
    Send(fd, request, Json{{"type", "credit"}, {"pieces", 4}});
    while (true) {
        auto packet = Receive(fd);
        REQUIRE(packet.request == request);
        const auto message = Json::parse(packet.message);
        if (message["type"] == "answer_end") {
            file.end = message;
            return file;
        }
        REQUIRE(message == Json{{"type", "answer_piece"}});
        REQUIRE(packet.parts.size() == 1);
        REQUIRE(packet.parts.front().size() <= kPieceBytes);
        file.bytes += packet.parts.front();
        ++file.pieces;
        if (on_piece(file.pieces)) {
            Send(fd, request, Json{{"type", "credit"}, {"pieces", 1}});
        }
    }
}

bool Readable(int fd, int timeout_ms) {
    pollfd waiting{fd, POLLIN, 0};
    return poll(&waiting, 1, timeout_ms) > 0;
}

std::uint64_t ResidentBytes(pid_t pid) {
    std::ifstream status("/proc/" + std::to_string(pid) + "/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return std::stoull(line.substr(6)) * 1024;
        }
    }
    FAIL("no VmRSS line");
    return 0;
}

void ExpectAttachRefused(SocketPair& pair, ChannelSettings settings = {}) {
    REQUIRE_THROWS_AS(ServiceChannel::Attach(pair.Worker(), settings, []() {}), ChannelError);
}

}  // namespace

TEST_CASE("Channel frames carry a message and parts of any size", "[service-channel][frames]") {
    SocketPair pair;
    Packet sent;
    sent.request = 42;
    sent.message = R"({"type":"answer"})";
    sent.parts   = {std::string(3 * kMaxFramePayloadBytes + 17, 'x'), "", "tail"};
    std::thread writer([&]() { WriteAll(pair.Service(), EncodePacket(sent)); });
    Packet received;
    const auto status = ReadPacket(pair.Worker(), kTestLimits, received);
    writer.join();
    REQUIRE(status == ReadStatus::kPacket);
    REQUIRE(received.request == sent.request);
    REQUIRE(received.message == sent.message);
    REQUIRE(received.parts == sent.parts);
}

TEST_CASE("Channel frames report a channel that closes between packets", "[service-channel][frames]") {
    SocketPair pair;
    pair.CloseService();
    Packet packet;
    REQUIRE(ReadPacket(pair.Worker(), kTestLimits, packet) == ReadStatus::kClosed);
}

TEST_CASE("Channel frames refuse malformed and oversized packets", "[service-channel][frames]") {
    struct Case {
        const char* name;
        std::string bytes;
        PacketLimits limits;
    };
    const std::vector<Case> cases{
        {"unknown kind", Frame(1, 3, "{}"), kTestLimits},
        {"reserved byte set", Frame(1, 2, "{}", 1), kTestLimits},
        {"frame above the frame limit", Frame(1, 2, "", 0, kMaxFramePayloadBytes + 1), kTestLimits},
        {"empty continuing frame", Frame(1, 0, ""), kTestLimits},
        {"interleaved request", Frame(1, 1, "{}") + Frame(2, 2, "body"), kTestLimits},
        {"channel ends inside a packet", Frame(1, 1, "{}"), kTestLimits},
        {"channel ends inside a header", Frame(1, 2, "{}").substr(0, 8), kTestLimits},
        {"channel ends inside a payload", Frame(1, 2, "{}", 0, 10), kTestLimits},
        {"packet above the packet limit", Frame(1, 2, std::string(11, 'x')), PacketLimits{10, 4}},
        {"more parts than allowed", Frame(1, 1, "{}") + Frame(1, 2, "body"), PacketLimits{1024, 1}},
    };
    for (const auto& item : cases) {
        INFO(item.name);
        SocketPair pair;
        WriteAll(pair.Service(), item.bytes);
        REQUIRE(shutdown(pair.Service(), SHUT_WR) == 0);
        Packet packet;
        REQUIRE_THROWS_AS(ReadPacket(pair.Worker(), item.limits, packet), FrameError);
    }
}

TEST_CASE("The worker refuses a channel whose greeting is missing or wrong", "[service-channel][greeting]") {
    SocketPair pair;
    const auto parent       = static_cast<std::uint32_t>(getppid());
    const auto parent_stamp = ReadCreationStamp(getppid());
    REQUIRE(parent_stamp.has_value());

    SECTION("no greeting in time") {
        ChannelSettings settings;
        settings.greeting_timeout_ms = 50;
        ExpectAttachRefused(pair, settings);
    }
    SECTION("the channel closes before the greeting") {
        pair.CloseService();
        ExpectAttachRefused(pair);
    }
    SECTION("the first message is not a greeting") {
        auto hello    = Hello(parent, *parent_stamp);
        hello["type"] = "started";
        Send(pair.Service(), 0, hello);
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting has a request number") {
        Send(pair.Service(), 7, Hello(parent, *parent_stamp));
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting speaks another protocol version") {
        auto hello       = Hello(parent, *parent_stamp);
        hello["version"] = kProtocolVersion + 1;
        Send(pair.Service(), 0, hello);
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting asks for pieces outside 64 KiB to 16 MiB") {
        for (const std::uint64_t piece_bytes :
             std::vector<std::uint64_t>{kPieceBytes - 1, (16ULL << 20) + 1}) {
            SocketPair other;
            Send(other.Service(), 0, Hello(parent, *parent_stamp, piece_bytes));
            ExpectAttachRefused(other);
        }
    }
    SECTION("the greeting names an unknown outbound kind or a short key") {
        for (const auto& [field, value] : std::vector<std::pair<std::string, Json>>{
                 {"egress", Json::array({"telnet"})},
                 {"egress", Json::array({"camera"})},
                 {"secret_key", std::string(62, 'a')},
                 {"secret_key", std::string(64, 'G')},
                 {"openvino_device", "auto"},
#ifndef ANET_VISION_NN_USE_OPENVINO_BACKEND
                 // OVN-3: a build without OpenVINO runs on the CPU only.
                 {"openvino_device", "gpu"},
#endif
                 {"listeners", Json{{"gb28181", nullptr}}},
                 {"listeners",
                  Json{{"gb28181", {{"sip_address", "0.0.0.0:5060"}, {"media_address", "10.0.0.2:9000"}}},
                       {"responder_interface", nullptr}}}}) {
            SocketPair other;
            auto hello   = Hello(parent, *parent_stamp);
            hello[field] = value;
            Send(other.Service(), 0, hello);
            ExpectAttachRefused(other);
        }
    }
    SECTION("the greeting carries a field the protocol does not define") {
        auto hello          = Hello(parent, *parent_stamp);
        hello["credential"] = "anything";
        Send(pair.Service(), 0, hello);
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting names a process that is not the parent") {
        Send(pair.Service(), 0, Hello(static_cast<std::uint32_t>(getpid()), OwnCreationStamp()));
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting names the parent with another start time") {
        Send(pair.Service(), 0, Hello(parent, *parent_stamp + 1));
        ExpectAttachRefused(pair);
    }
    SECTION("the greeting is not JSON") {
        Packet packet;
        packet.message = "not json";
        WriteAll(pair.Service(), EncodePacket(packet));
        ExpectAttachRefused(pair);
    }
}

TEST_CASE("A worker greeted by its parent serves requests with the caller's pseudonym",
          "[service-channel][handshake]") {
    SocketPair pair;
    ChannelSettings settings;
    settings.request_threads = 1;
    settings.request_queue   = 1;
    ForkedWorker worker(pair, settings);
    Greet(pair.Service(), worker.Pid());

    Send(pair.Service(), 1, Request(kEchoRoute), {R"({"a":1})"});
    const auto echo = Receive(pair.Service());
    REQUIRE(echo.request == 1);
    REQUIRE(Json::parse(echo.message) == Json{{"type", "answer"}, {"status", 200}});
    REQUIRE(echo.parts.size() == 1);
    const auto echoed = Json::parse(echo.parts.front());
    REQUIRE(echoed["principal"] == test::kServiceCallerPseudonym);
    REQUIRE(echoed["serviceChannel"] == true);
    REQUIRE(echoed["method"] == "POST");
    REQUIRE(echoed["body"] == R"({"a":1})");

    Send(pair.Service(), 2, Request(kMissingRoute), {"{}"});
    const auto missing = Receive(pair.Service());
    REQUIRE(missing.request == 2);
    REQUIRE(Json::parse(missing.message)["status"] == 404);

    auto forged          = Request(kEchoRoute);
    forged["credential"] = "session-token";
    Send(pair.Service(), 3, forged, {"{}"});
    const auto malformed = Receive(pair.Service());
    REQUIRE(malformed.request == 3);
    REQUIRE(Json::parse(malformed.message) == Json{{"type", "failed"}, {"reason", "malformed"}});

    auto unknown_method      = Request(kEchoRoute);
    unknown_method["method"] = "delete";
    Send(pair.Service(), 4, unknown_method, {"{}"});
    REQUIRE(Json::parse(Receive(pair.Service()).message) ==
            Json{{"type", "failed"}, {"reason", "malformed"}});

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
}

TEST_CASE("A worker serves media only as regular files inside its directories", "[service-channel][media]") {
    namespace fs = std::filesystem;
    const fs::path root =
        fs::temp_directory_path() / ("anet_vision_channel_media_" + std::to_string(getpid()));
    fs::remove_all(root);
    const auto data    = root / "data";
    const auto outside = root / "outside";
    fs::create_directories(data / "event" / "2026");
    fs::create_directories(data / "weblibPic" / "facePicture");
    fs::create_directories(data / "conf");
    fs::create_directories(outside);
    std::ofstream(data / "event" / "2026" / "snap.jpg") << "jpeg";
    std::ofstream(data / "weblibPic" / "facePicture" / "1.jpg") << "face";
    std::ofstream(data / "conf" / "auth.json") << "secret";
    std::ofstream(outside / "secret.txt") << "secret";
    fs::create_symlink(outside / "secret.txt", data / "event" / "link.jpg");
    fs::create_directory_symlink(outside, data / "event" / "out");
    test::ScopedPathOverride paths(data.string(), (root / "app").string());

    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    const auto ask = [&pair](std::uint64_t request, const std::string& directory, const std::string& path) {
        Send(pair.Service(), request, Json{{"type", "media"}, {"directory", directory}, {"path", path}});
    };
    const auto media = [&pair, &ask](std::uint64_t request, const std::string& directory,
                                     const std::string& path) {
        ask(request, directory, path);
        auto answer = Receive(pair.Service());
        REQUIRE(answer.request == request);
        return answer;
    };

    ask(1, "event", "2026/snap.jpg");
    const auto snapshot = ReceiveFile(pair.Service(), 1);
    REQUIRE(snapshot.start ==
            Json{{"type", "answer_start"}, {"name", "snap.jpg"}, {"size", 4}, {"range", nullptr}});
    REQUIRE(snapshot.bytes == "jpeg");
    REQUIRE(snapshot.end == Json{{"type", "answer_end"}, {"sha256", Sha256Hex("jpeg")}});
    ask(2, "weblibPic", "facePicture/1.jpg");
    REQUIRE(ReceiveFile(pair.Service(), 2).bytes == "face");

    std::uint64_t request = 3;
    for (const auto& [directory, path] :
         std::vector<std::pair<std::string, std::string>>{{"event", "link.jpg"},
                                                          {"event", "out/secret.txt"},
                                                          {"event", "../conf/auth.json"},
                                                          {"event", "2026//snap.jpg"},
                                                          {"event", ""},
                                                          {"event", "2026"},
                                                          {"conf", "auth.json"},
                                                          {"event", "missing.jpg"}}) {
        const auto refused = media(request++, directory, path);
        INFO(directory << "/" << path);
        REQUIRE(Json::parse(refused.message)["status"] == 404);
        REQUIRE(refused.parts.size() == 1);
        REQUIRE(refused.parts.front().find("secret") == std::string::npos);
    }

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
    fs::remove_all(root);
}

TEST_CASE("A file answer streams as declared pieces under credit, from a range when asked",
          "[service-channel][stream]") {
    namespace fs = std::filesystem;
    const fs::path root =
        fs::temp_directory_path() / ("anet_vision_channel_stream_" + std::to_string(getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "data" / "event");
    std::string contents(kPieceBytes * 7 / 2, '\0');
    for (std::size_t index = 0; index < contents.size(); ++index) {
        contents[index] = static_cast<char>(index % 251);
    }
    std::ofstream(root / "data" / "event" / "clip.mp4", std::ios::binary) << contents;
    test::ScopedPathOverride paths((root / "data").string(), (root / "app").string());

    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    const auto media = [&pair](std::uint64_t request, const Json& range) {
        Send(pair.Service(), request,
             Json{{"type", "media"}, {"directory", "event"}, {"path", "clip.mp4"}, {"range", range}});
    };

    media(1, nullptr);
    auto start = Receive(pair.Service());
    REQUIRE(
        Json::parse(start.message) ==
        Json{{"type", "answer_start"}, {"name", "clip.mp4"}, {"size", contents.size()}, {"range", nullptr}});
    REQUIRE_FALSE(Readable(pair.Service(), 300));
    Send(pair.Service(), 1, Json{{"type", "credit"}, {"pieces", 1}});
    auto first = Receive(pair.Service());
    REQUIRE(first.parts.front() == contents.substr(0, kPieceBytes));
    REQUIRE_FALSE(Readable(pair.Service(), 300));
    Send(pair.Service(), 1, Json{{"type", "credit"}, {"pieces", 8}});
    std::string rest;
    std::size_t pieces = 1;
    while (true) {
        auto packet = Receive(pair.Service());
        if (Json::parse(packet.message)["type"] == "answer_end") {
            REQUIRE(Json::parse(packet.message)["sha256"] == Sha256Hex(contents));
            break;
        }
        rest += packet.parts.front();
        ++pieces;
    }
    REQUIRE(pieces == 4);
    REQUIRE(contents.substr(0, kPieceBytes) + rest == contents);

    const auto total = contents.size();
    for (const auto& [range, offset, length] : std::vector<std::tuple<Json, std::size_t, std::size_t>>{
             {Json{{"kind", "bytes"}, {"first", 100}, {"last", 199}}, 100, 100},
             {Json{{"kind", "bytes"}, {"first", total - 5}, {"last", nullptr}}, total - 5, 5},
             {Json{{"kind", "bytes"}, {"first", 70000}, {"last", total * 2}}, 70000, total - 70000},
             {Json{{"kind", "suffix"}, {"length", 10}}, total - 10, 10},
             {Json{{"kind", "suffix"}, {"length", total * 2}}, 0, total},
             {Json{{"kind", "bytes"}, {"first", total}, {"last", nullptr}}, total, 0},
             {Json{{"kind", "suffix"}, {"length", 0}}, total, 0}}) {
        INFO(range.dump());
        media(2, range);
        const auto file = ReceiveFile(pair.Service(), 2);
        REQUIRE(file.start["size"] == length);
        REQUIRE(file.start["range"] == Json{{"offset", offset}, {"total", total}});
        REQUIRE(file.bytes == contents.substr(offset, length));
        REQUIRE(file.end["sha256"] == Sha256Hex(contents.substr(offset, length)));
    }

    media(3, Json{{"kind", "bytes"}, {"first", 9}, {"last", 1}});
    REQUIRE(Json::parse(Receive(pair.Service()).message) ==
            Json{{"type", "failed"}, {"reason", "malformed"}});

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
    fs::remove_all(root);
}

TEST_CASE("Sealed alarm media streams as its content, whole and by range",
          "[service-channel][stream][sealed]") {
    namespace fs = std::filesystem;
    const fs::path root =
        fs::temp_directory_path() / ("anet_vision_channel_sealed_" + std::to_string(getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "data" / "event");
    std::string contents(200000, '\0');
    for (std::size_t index = 0; index < contents.size(); ++index) {
        contents[index] = static_cast<char>(index % 253);
    }
    REQUIRE(util::media::WriteSealedFile((root / "data" / "event" / "clip.mp4").string(), contents));
    test::ScopedPathOverride paths((root / "data").string(), (root / "app").string());

    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    Send(pair.Service(), 1, Json{{"type", "media"}, {"directory", "event"}, {"path", "clip.mp4"}});
    const auto whole = ReceiveFile(pair.Service(), 1);
    REQUIRE(whole.start["size"] == contents.size());
    REQUIRE(whole.bytes == contents);
    Send(pair.Service(), 2,
         Json{{"type", "media"},
              {"directory", "event"},
              {"path", "clip.mp4"},
              {"range", {{"kind", "bytes"}, {"first", 65530}, {"last", 131080}}}});
    const auto range = ReceiveFile(pair.Service(), 2);
    REQUIRE(range.bytes == contents.substr(65530, 131080 - 65530 + 1));

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
    fs::remove_all(root);
}

TEST_CASE("A cancelled stream stops within a piece and its temporary export is deleted",
          "[service-channel][stream]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    const auto export_gone = []() {
        for (int attempt = 0; attempt < 100 && std::filesystem::exists(ExportPath()); ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return !std::filesystem::exists(ExportPath());
    };

    Send(pair.Service(), 1, Request(kExportRoute), {"{}"});
    const auto whole = ReceiveFile(pair.Service(), 1);
    REQUIRE(whole.start["name"] == "export.bin");
    REQUIRE(whole.bytes == std::string(10 * kPieceBytes, 'e'));
    REQUIRE(export_gone());

    Send(pair.Service(), 2, Request(kExportRoute), {"{}"});
    const auto cancelled = ReceiveFile(pair.Service(), 2, [&pair](std::size_t piece) {
        if (piece == 2) {
            Send(pair.Service(), 2, Json{{"type", "cancel"}});
        }
        return piece < 2;
    });
    REQUIRE(cancelled.end == Json{{"type", "answer_end"}, {"sha256", nullptr}});
    REQUIRE(cancelled.pieces <= 5);
    REQUIRE(export_gone());

    // Credit and a cancel for a stream that has ended change nothing.
    Send(pair.Service(), 2, Json{{"type", "credit"}, {"pieces", 1}});
    Send(pair.Service(), 2, Json{{"type", "cancel"}});
    Send(pair.Service(), 3, Request(kEchoRoute), {"{}"});
    REQUIRE(Receive(pair.Service()).request == 3);

    Send(pair.Service(), 4, Json{{"type", "credit"}, {"pieces", 65}});
    REQUIRE(worker.WaitForExit() == 1);
}

TEST_CASE("A live view streams under credit from its header and ends as its reader or reason says",
          "[service-channel][live]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    const auto live = [&pair](std::uint64_t request, const std::string& channel) {
        Send(pair.Service(), request, Json{{"type", "live"}, {"channel", channel}, {"algorithm", "77777"}});
    };

    // LIV-2: a start, then nothing until credit, then pieces of at most the
    // piece size that begin with the header (LIV-3).
    live(1, "cam");
    REQUIRE(Json::parse(Receive(pair.Service()).message) == Json{{"type", "live_start"}});
    REQUIRE_FALSE(Readable(pair.Service(), 300));
    Send(pair.Service(), 1, Json{{"type", "credit"}, {"pieces", 3}});
    std::string received;
    for (int piece = 0; piece < 3; ++piece) {
        const auto packet = Receive(pair.Service());
        REQUIRE(packet.request == 1);
        REQUIRE(Json::parse(packet.message) == Json{{"type", "live_piece"}});
        REQUIRE(packet.parts.size() == 1);
        REQUIRE(packet.parts.front().size() <= kPieceBytes);
        received += packet.parts.front();
    }
    REQUIRE(received.rfind("HDR", 0) == 0);
    REQUIRE(received.find("tag-") == 3);
    REQUIRE_FALSE(Readable(pair.Service(), 200));

    // LIV-5: a cancel ends it as cancelled.
    Send(pair.Service(), 1, Json{{"type", "cancel"}});
    REQUIRE(Json::parse(Receive(pair.Service()).message) ==
            Json{{"type", "live_end"}, {"reason", "cancelled"}});

    // LIV-2: views that cannot start answer with their reason.
    live(2, "missing");
    const auto missing = Receive(pair.Service());
    REQUIRE(Json::parse(missing.message) == Json{{"type", "answer"}, {"status", 404}});
    live(3, "busy");
    REQUIRE(Json::parse(Receive(pair.Service()).message) == Json{{"type", "failed"}, {"reason", "busy"}});
    live(4, "broken");
    const auto broken = Receive(pair.Service());
    REQUIRE(Json::parse(broken.message) == Json{{"type", "answer"}, {"status", 500}});
    REQUIRE(broken.parts.front().find("DemuxNoData") != std::string::npos);

    // LIV-4: a reader given no credit while the view floods is ended behind.
    live(5, "flood");
    REQUIRE(Json::parse(Receive(pair.Service()).message) == Json{{"type", "live_start"}});
    REQUIRE(Readable(pair.Service(), 10000));
    const auto behind = Receive(pair.Service());
    REQUIRE(behind.request == 5);
    REQUIRE(Json::parse(behind.message) == Json{{"type", "live_end"}, {"reason", "behind"}});

    Send(pair.Service(), 6, Json{{"type", "live"}, {"channel", "cam"}, {"algorithm", ""}, {"extra", 1}});
    REQUIRE(Json::parse(Receive(pair.Service()).message) ==
            Json{{"type", "failed"}, {"reason", "malformed"}});

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
}

TEST_CASE("A worker holds at most a piece of a large file in memory", "[service-channel][stream]") {
    namespace fs                        = std::filesystem;
    constexpr std::uint64_t kLargePiece = 1 << 20;
    constexpr std::uint64_t kSize       = 1ULL << 30;
    const fs::path root =
        fs::temp_directory_path() / ("anet_vision_channel_large_" + std::to_string(getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "data" / "event");
    { std::ofstream(root / "data" / "event" / "large.bin"); }
    fs::resize_file(root / "data" / "event" / "large.bin", kSize);
    test::ScopedPathOverride paths((root / "data").string(), (root / "app").string());

    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid(), {}, kLargePiece);
    // One small file first, so the stream thread's own start-up is part of
    // the idle level.
    std::ofstream(root / "data" / "event" / "small.bin") << std::string(kLargePiece, 's');
    Send(pair.Service(), 1, Json{{"type", "media"}, {"directory", "event"}, {"path", "small.bin"}});
    std::size_t pieces = 0;
    Receive(pair.Service());
    Send(pair.Service(), 1, Json{{"type", "credit"}, {"pieces", 4}});
    while (Json::parse(Receive(pair.Service()).message)["type"] != "answer_end") {
    }
    const auto idle = ResidentBytes(worker.Pid());

    Send(pair.Service(), 2, Json{{"type", "media"}, {"directory", "event"}, {"path", "large.bin"}});
    REQUIRE(Json::parse(Receive(pair.Service()).message)["size"] == kSize);
    Send(pair.Service(), 2, Json{{"type", "credit"}, {"pieces", 4}});
    std::uint64_t most  = idle;
    std::uint64_t bytes = 0;
    while (true) {
        Packet packet;
        REQUIRE(ReadPacket(pair.Service(), PacketLimits{2 << 20, 2}, packet) == ReadStatus::kPacket);
        if (Json::parse(packet.message)["type"] == "answer_end") {
            REQUIRE(Json::parse(packet.message)["sha256"].is_string());
            break;
        }
        bytes += packet.parts.front().size();
        if (++pieces % 64 == 0) {
            most = std::max(most, ResidentBytes(worker.Pid()));
        }
        Send(pair.Service(), 2, Json{{"type", "credit"}, {"pieces", 1}});
    }
    REQUIRE(bytes == kSize);
    INFO("idle " << idle << ", most " << most);
    REQUIRE(most - idle < 2 * kLargePiece);

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
    fs::remove_all(root);
}

TEST_CASE("A worker whose pool is full answers busy at once", "[service-channel][busy]") {
    SocketPair pair;
    ChannelSettings settings;
    settings.request_threads = 1;
    settings.request_queue   = 1;
    ForkedWorker worker(pair, settings);
    Greet(pair.Service(), worker.Pid());

    for (std::uint64_t request : {10, 11, 12}) {
        Send(pair.Service(), request, Request(kSlowRoute), {"{}"});
    }
    const Json busy   = {{"type", "failed"}, {"reason", "busy"}};
    const Json served = {{"type", "answer"}, {"status", 200}};
    const auto first  = Receive(pair.Service());
    REQUIRE((first.request == 11 || first.request == 12));
    REQUIRE(Json::parse(first.message) == busy);
    const std::uint64_t other = first.request == 11 ? 12 : 11;
    const auto rest           = ReceiveFor(pair.Service(), {10, other});
    REQUIRE(Json::parse(rest.at(10).message) == served);
    const auto other_answer = Json::parse(rest.at(other).message);
    REQUIRE((other_answer == busy || other_answer == served));

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
}

TEST_CASE("A worker stops when the service breaks the protocol or closes the channel",
          "[service-channel][violation]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());

    SECTION("a malformed frame") {
        WriteAll(pair.Service(), Frame(1, 9, "{}"));
        REQUIRE(worker.WaitForExit() == 1);
    }
    SECTION("an unsolicited request") {
        Send(pair.Service(), 0, Request(kEchoRoute), {"{}"});
        REQUIRE(worker.WaitForExit() == 1);
    }
    SECTION("a message the worker never receives") {
        Send(pair.Service(), 5, Json{{"type", "answer"}, {"status", 200}}, {"{}"});
        REQUIRE(worker.WaitForExit() == 1);
    }
    SECTION("the channel closes") {
        pair.CloseService();
        REQUIRE(worker.WaitForExit() == 1);
    }
}

TEST_CASE("A worker takes its models only as sealed descriptors and loads them through them",
          "[service-channel][handover]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    std::vector<util::HandedModel> models;
    models.push_back(test::MakeHandedModel("9275710", test::HandedConfig("9275710")));
    models.push_back(test::MakeHandedModel("7982161", test::HandedConfig("7982161")));
    Greet(pair.Service(), worker.Pid(), models);

    Send(pair.Service(), 1, Request(kModelsRoute), {"{}"});
    const auto answer = Receive(pair.Service());
    REQUIRE(Json::parse(answer.message)["status"] == 200);
    const auto handed = Json::parse(answer.parts.front());
    REQUIRE(handed.size() == 2);
    CHECK(handed[0]["code"] == "9275710");
    CHECK(handed[1]["code"] == "7982161");
    for (const auto& model : handed) {
        CHECK(model["config_path"].get<std::string>().rfind("/proc/self/fd/", 0) == 0);
        CHECK(model["model_path"].get<std::string>().rfind("/proc/self/fd/", 0) == 0);
    }
    CHECK(handed[1]["config"] == test::HandedConfig("7982161"));

    Send(pair.Service(), 0, Json{{"type", "shutdown"}});
    REQUIRE(worker.WaitForExit() == 0);
    CloseHanded(models);
}

TEST_CASE("A worker refuses models this build cannot use and does not start", "[service-channel][handover]") {
    const auto expect_refused = [](std::vector<util::HandedModel> models, const std::string& reason) {
        SocketPair pair;
        ForkedWorker worker(pair, ChannelSettings{});
        Started(pair.Service(), worker.Pid());
        HandOver(pair.Service(), models);
        const auto refused = Json::parse(Receive(pair.Service()).message);
        REQUIRE(refused["type"] == "models_refused");
        REQUIRE(refused["refusals"].size() == 1);
        CHECK_THAT(refused["refusals"][0]["reason"].get<std::string>(),
                   Catch::Matchers::ContainsSubstring(reason));
        CHECK(worker.WaitForExit() == 2);
        CloseHanded(models);
    };
    const auto one = [](util::HandedModel model) {
        std::vector<util::HandedModel> models;
        models.push_back(model);
        return models;
    };
    const auto chip = std::string(util::kModelChipLabel);

    SECTION("another algorithm code") {
        expect_refused(one(test::MakeHandedModel("7982161", test::HandedConfig("9275710"))),
                       "algorithm_code");
    }
    SECTION("another chip") {
        expect_refused(one(test::MakeHandedModel("7982161", test::HandedConfig("7982161", "BM0000"))),
                       "chip_type");
    }
    SECTION("no network") {
        expect_refused(one(test::MakeHandedModel("7982161", test::HandedConfig("7982161", chip, ""))),
                       "lists no network");
    }
    SECTION("a file named in the config that was not handed") {
        expect_refused(one(test::MakeHandedModel(
                           "7982161", test::HandedConfig("7982161", chip, R"({"file_name":"x"})"))),
                       "was not handed");
    }
    SECTION("a file handed twice") {
        auto model = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
        model.others.push_back(util::HandedFile{"vocab.txt", test::SealedMemoryFile("a"), 1});
        model.others.push_back(util::HandedFile{"vocab.txt", test::SealedMemoryFile("b"), 1});
        expect_refused(one(model), "handed twice");
    }
    SECTION("a model file of another format") {
        auto model       = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
        model.model.name = "model.bin";
        expect_refused(one(model), "model file");
    }
    SECTION("a size other than the descriptor's") {
        auto model = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
        model.model.bytes += 1;
        expect_refused(one(model), "bytes");
    }
    SECTION("a descriptor that is not sealed") {
        auto model = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
        close(model.model.fd);
        model.model.fd = test::SealedMemoryFile("weights", false);
        expect_refused(one(model), "not sealed");
    }
    SECTION("two models with one code") {
        std::vector<util::HandedModel> models;
        models.push_back(test::MakeHandedModel("7982161", test::HandedConfig("7982161")));
        auto second   = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
        second.digest = std::string(64, 'f');
        models.push_back(second);
        SocketPair pair;
        ForkedWorker worker(pair, ChannelSettings{});
        Started(pair.Service(), worker.Pid());
        HandOver(pair.Service(), models);
        const auto refused = Json::parse(Receive(pair.Service()).message);
        REQUIRE(refused["type"] == "models_refused");
        REQUIRE(refused["refusals"].size() == 1);
        CHECK(refused["refusals"][0]["digest"] == std::string(64, 'f'));
        CHECK_THAT(refused["refusals"][0]["reason"].get<std::string>(),
                   Catch::Matchers::ContainsSubstring("another handed model"));
        CHECK(worker.WaitForExit() == 2);
        CloseHanded(models);
    }
}

TEST_CASE("A worker ends on a handover that breaks the protocol", "[service-channel][handover]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Started(pair.Service(), worker.Pid());
    std::vector<util::HandedModel> models;
    models.push_back(test::MakeHandedModel("7982161", test::HandedConfig("7982161")));
    const auto& model = models.front();

    SECTION("a request before the models end") {
        SendWithDescriptors(pair.Service(), 1, Request(kEchoRoute), {model.config.fd});
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("two descriptors on one model file") {
        Send(pair.Service(), 0, ModelMessage(model));
        SendWithDescriptors(pair.Service(), 0, ModelFileMessage(model.config),
                            {model.config.fd, model.model.fd});
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("a model file without a descriptor") {
        Send(pair.Service(), 0, ModelMessage(model));
        Send(pair.Service(), 0, ModelFileMessage(model.config));
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("more files than a model may hold") {
        Send(pair.Service(), 0, ModelMessage(model));
        SendWithDescriptors(pair.Service(), 0, ModelFileMessage(model.config), {model.config.fd});
        SendWithDescriptors(pair.Service(), 0, ModelFileMessage(model.model), {model.model.fd});
        for (std::size_t index = 0; index < util::kMaxModelDataFiles; ++index) {
            util::HandedFile other{"part" + std::to_string(index) + ".bin", model.model.fd,
                                   model.model.bytes};
            SendWithDescriptors(pair.Service(), 0, ModelFileMessage(other), {model.model.fd});
        }
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("a descriptor on the model message") {
        SendWithDescriptors(pair.Service(), 0, ModelMessage(model), {model.config.fd});
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("a model message with an unknown field") {
        auto message    = ModelMessage(model);
        message["path"] = "/data/anet/vision/resource/models";
        Send(pair.Service(), 0, message);
        CHECK(worker.WaitForExit() == 2);
    }
    SECTION("more models than a worker takes") {
        for (std::size_t index = 0; index < util::kMaxHandedModels; ++index) {
            Send(pair.Service(), 0, ModelMessage(model));
            SendWithDescriptors(pair.Service(), 0, ModelFileMessage(model.config), {model.config.fd});
            SendWithDescriptors(pair.Service(), 0, ModelFileMessage(model.model), {model.model.fd});
        }
        Send(pair.Service(), 0, ModelMessage(model));
        CHECK(worker.WaitForExit() == 2);
    }
    CloseHanded(models);
}

TEST_CASE("A serving worker ends when a request carries a descriptor", "[service-channel][handover]") {
    SocketPair pair;
    ForkedWorker worker(pair, ChannelSettings{});
    Greet(pair.Service(), worker.Pid());
    const int stray = test::SealedMemoryFile("stray");
    SendWithDescriptors(pair.Service(), 1, Request(kEchoRoute), {stray});
    close(stray);
    CHECK(worker.WaitForExit() == 1);
}
