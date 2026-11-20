#include "network/channel/ServiceChannel.h"

#include <event2/buffer.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string_view>
#include <utility>

#include "network/http/MultipartStreamParser.h"
#include "nlohmann/json.hpp"
#include "util/Egress.h"
#include "util/FileUtil.h"
#include "util/HandedModels.h"
#include "util/JsonStructUtil.h"
#include "util/Listeners.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/SealedMedia.h"
#include "util/SecretBox.h"
#include "util/UuidUtil.h"

namespace anet::vision::network::channel {
namespace {

    using Json = nlohmann::json;

    constexpr std::uint64_t kUnsolicitedRequest = 0;
    constexpr PacketLimits kGreetingLimits{64 * 1024, 1};
    constexpr std::uint64_t kMinPieceBytes  = 64ULL << 10;
    constexpr std::uint64_t kMaxPieceBytes  = 16ULL << 20;
    constexpr std::uint64_t kMaxCreditGrant = 64;

    class ScopedFd {
    public:
        explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
        ~ScopedFd() {
            if (fd_ >= 0) {
                close(fd_);
            }
        }
        ScopedFd(const ScopedFd&)            = delete;
        ScopedFd& operator=(const ScopedFd&) = delete;
        [[nodiscard]] int Get() const noexcept {
            return fd_;
        }
        int Release() noexcept {
            const int fd = fd_;
            fd_          = -1;
            return fd;
        }
        void Reset(int fd) noexcept {
            if (fd_ >= 0) {
                close(fd_);
            }
            fd_ = fd;
        }

    private:
        int fd_;
    };

    bool HasOnlyKeys(const Json& object, std::initializer_list<std::string_view> keys) {
        if (!object.is_object()) {
            return false;
        }
        for (const auto& item : object.items()) {
            bool known = false;
            for (const auto key : keys) {
                known = known || item.key() == key;
            }
            if (!known) {
                return false;
            }
        }
        return true;
    }

    std::string TextField(const Json& object, const char* key) {
        const auto it = object.find(key);
        if (it == object.end() || !it->is_string()) {
            throw std::invalid_argument(std::string("the field ") + key + " is missing or not text");
        }
        return it->get<std::string>();
    }

    std::uint64_t NumberField(const Json& object, const char* key) {
        const auto it = object.find(key);
        if (it == object.end() || !it->is_number_unsigned()) {
            throw std::invalid_argument(std::string("the field ") + key + " is missing or not a number");
        }
        return it->get<std::uint64_t>();
    }

    /// A 32-byte key sent as 64 lowercase hex characters.
    std::string KeyField(const Json& object, const char* key) {
        const auto hex = TextField(object, key);
        if (hex.size() != 64 || hex.find_first_not_of("0123456789abcdef") != std::string::npos) {
            throw std::invalid_argument(std::string("the ") + key + " is not 32 bytes of hex");
        }
        std::string bytes;
        for (std::size_t index = 0; index < hex.size(); index += 2) {
            bytes.push_back(static_cast<char>(std::stoi(hex.substr(index, 2), nullptr, 16)));
        }
        return bytes;
    }

    std::string ErrorBody(const char* code, const std::string& text) {
        return Json{{"resCode", 0}, {"resMsg", Json::array({Json{{"msgCode", code}, {"msgText", text}}})}}
            .dump();
    }

    bool IsSafeComponent(std::string_view component) {
        if (component.empty() || component == "." || component == "..") {
            return false;
        }
        for (const unsigned char character : component) {
            if (character < 0x20 || character > 0x7e || character == '\\' || character == '/') {
                return false;
            }
        }
        return true;
    }

    std::vector<std::string> SplitPath(const std::string& path) {
        std::vector<std::string> components;
        std::size_t begin = 0;
        while (true) {
            const auto end = path.find('/', begin);
            components.push_back(
                path.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
            if (end == std::string::npos) {
                return components;
            }
            begin = end + 1;
        }
    }

    /// A running SHA-256 of a stream's bytes (specs/0038, VSA-1).
    class StreamHash {
    public:
        StreamHash() : context_(EVP_MD_CTX_new()) {
            if (context_ == nullptr || EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) != 1) {
                throw std::runtime_error("a SHA-256 context could not be made");
            }
        }
        ~StreamHash() {
            EVP_MD_CTX_free(context_);
        }
        StreamHash(const StreamHash&)            = delete;
        StreamHash& operator=(const StreamHash&) = delete;

        void Update(const std::string& bytes) {
            if (EVP_DigestUpdate(context_, bytes.data(), bytes.size()) != 1) {
                throw std::runtime_error("a stream's bytes could not be hashed");
            }
        }
        std::string FinishHex() {
            std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
            unsigned int length = 0;
            if (EVP_DigestFinal_ex(context_, digest.data(), &length) != 1) {
                throw std::runtime_error("a stream's digest could not be finished");
            }
            return HexOf(digest.data(), length);
        }

    private:
        static std::string HexOf(const unsigned char* bytes, std::size_t count);
        EVP_MD_CTX* context_;
    };

    std::string StreamHash::HexOf(const unsigned char* bytes, std::size_t count) {
        static constexpr char kDigits[] = "0123456789abcdef";
        std::string text;
        text.reserve(count * 2);
        for (std::size_t index = 0; index < count; ++index) {
            text.push_back(kDigits[bytes[index] >> 4]);
            text.push_back(kDigits[bytes[index] & 0x0f]);
        }
        return text;
    }

    std::optional<ByteRange> RangeField(const Json& message) {
        const auto it = message.find("range");
        if (it == message.end() || it->is_null()) {
            return std::nullopt;
        }
        ByteRange range;
        const auto kind = TextField(*it, "kind");
        if (kind == "bytes" && HasOnlyKeys(*it, {"kind", "first", "last"})) {
            range.first     = NumberField(*it, "first");
            const auto last = it->find("last");
            if (last != it->end() && !last->is_null()) {
                range.last = NumberField(*it, "last");
                if (*range.last < range.first) {
                    throw std::invalid_argument("the range ends before it starts");
                }
            }
        } else if (kind == "suffix" && HasOnlyKeys(*it, {"kind", "length"})) {
            range.suffix = true;
            range.length = NumberField(*it, "length");
        } else {
            throw std::invalid_argument("the range is not a byte range");
        }
        return range;
    }

    const std::set<std::string>& MediaDirectories() {
        static const std::set<std::string> kDirectories{"event",   "web",      "camera",
                                                        "weblogo", "audioMng", "weblibPic"};
        return kDirectories;
    }

}  // namespace

struct ServiceChannel::Job {
    std::uint64_t request{0};
    bool media{false};
    bool live{false};
    std::string channel;
    std::string algorithm;
    std::string route;
    std::string method;
    std::string caller_id;
    std::string body_type;
    std::string content_type;
    std::string upload_id;
    std::string upload_offset;
    std::string body;
    std::string directory;
    std::string path;
    std::optional<ByteRange> range;
};

ServiceChannel::ServiceChannel(int fd, ChannelSettings settings, ProcessIdentity service,
                               int service_descriptor)
    : fd_(fd), settings_(settings), service_(service), service_descriptor_(service_descriptor) {}

ServiceChannel::~ServiceChannel() {
    util::egress::SetSink(nullptr);
    util::host::Install(nullptr);
    EndHostWaits();
    stopping_.store(true, std::memory_order_release);
    if (watch_thread_.joinable()) {
        watch_thread_.join();
    }
    if (service_descriptor_ >= 0) {
        close(service_descriptor_);
    }
}

std::unique_ptr<ServiceChannel> ServiceChannel::Attach(int fd, ChannelSettings settings,
                                                       ServiceExit on_service_exit) {
    pollfd waiting{fd, POLLIN, 0};
    int ready = 0;
    do {
        ready = poll(&waiting, 1, settings.greeting_timeout_ms);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) {
        throw ChannelError(std::string("the channel cannot be watched: ") + std::strerror(errno));
    }
    if (ready == 0) {
        throw ChannelError("no greeting arrived from the service in time");
    }
    Packet packet;
    try {
        if (ReadPacket(fd, kGreetingLimits, packet) == ReadStatus::kClosed) {
            throw ChannelError("the channel closed before the greeting");
        }
    } catch (const FrameError& error) {
        throw ChannelError(std::string("the greeting could not be read: ") + error.what());
    }
    const auto hello = Json::parse(packet.message, nullptr, false);
    ProcessIdentity service;
    std::uint64_t piece_bytes = 0;
    std::set<util::egress::Kind> egress;
    std::string discovery_interface;
    util::listeners::Set listeners;
    std::string openvino_device;
    std::string secret_key;
    std::string media_key;
    std::uint64_t retention_days = 0;
    try {
        if (packet.request != kUnsolicitedRequest ||
            !HasOnlyKeys(hello, {"type", "version", "service", "piece_bytes", "egress", "discovery_interface",
                                 "listeners", "openvino_device", "secret_key", "media_key", "retention_days"}) ||
            TextField(hello, "type") != "hello") {
            throw std::invalid_argument("the first message is not a greeting");
        }
        if (NumberField(hello, "version") != kProtocolVersion) {
            throw std::invalid_argument("the service speaks another protocol version");
        }
        const auto& identity = hello.at("service");
        if (!HasOnlyKeys(identity, {"process_id", "creation_stamp"})) {
            throw std::invalid_argument("the service's identity has unknown fields");
        }
        service.process_id     = static_cast<std::uint32_t>(NumberField(identity, "process_id"));
        service.creation_stamp = NumberField(identity, "creation_stamp");
        piece_bytes            = NumberField(hello, "piece_bytes");
        if (piece_bytes < kMinPieceBytes || piece_bytes > kMaxPieceBytes) {
            throw std::invalid_argument("the piece size is outside 64 KiB to 16 MiB");
        }
        // The site's outbound kinds and the key that seals stored credentials
        // arrive before any service starts (specs/0033, VEG-3 and VEG-6).
        const auto& kinds = hello.at("egress");
        if (!kinds.is_array()) {
            throw std::invalid_argument("the outbound kinds are not a list");
        }
        for (const auto& name : kinds) {
            const auto kind =
                name.is_string() ? util::egress::FromName(name.get<std::string>()) : std::nullopt;
            if (!kind || *kind == util::egress::Kind::kCamera) {
                throw std::invalid_argument("an outbound kind is unknown");
            }
            egress.insert(*kind);
        }
        const auto& interface_name = hello.at("discovery_interface");
        if (!interface_name.is_null()) {
            discovery_interface = TextField(hello, "discovery_interface");
        }
        // The listeners the site switched on (specs/0044, GBR-2).
        listeners      = util::listeners::Parse(hello.at("listeners"));
        // The OpenVINO device (specs/0037, OVN-3); a build without OpenVINO
        // runs on the CPU only and says so rather than ignore the choice.
        openvino_device = TextField(hello, "openvino_device");
        if (openvino_device != "cpu" && openvino_device != "gpu" && openvino_device != "npu") {
            throw std::invalid_argument("the OpenVINO device is not cpu, gpu or npu");
        }
#ifndef ANET_VISION_NN_USE_OPENVINO_BACKEND
        if (openvino_device != "cpu") {
            throw std::invalid_argument("this worker is not built with OpenVINO and runs on the CPU only");
        }
#endif
        secret_key     = KeyField(hello, "secret_key");
        media_key      = KeyField(hello, "media_key");
        retention_days = NumberField(hello, "retention_days");
        if (retention_days == 0) {
            throw std::invalid_argument("the retention is no days");
        }
    } catch (const std::exception& error) {
        throw ChannelError(std::string("the greeting is not valid: ") + error.what());
    }
    const auto service_pid = static_cast<pid_t>(service.process_id);
    if (getppid() != service_pid) {
        throw ChannelError("the greeting names a process that is not this worker's parent");
    }
    const int descriptor = OpenProcessDescriptor(service_pid);
    if (descriptor < 0) {
        throw ChannelError(std::string("the service cannot be watched: ") + std::strerror(errno));
    }
    const auto stamp = ReadCreationStamp(service_pid);
    if (!stamp || *stamp != service.creation_stamp) {
        close(descriptor);
        throw ChannelError("the greeting's identity does not match the parent process");
    }
    const auto own_stamp = ReadCreationStamp(getpid());
    if (!own_stamp) {
        close(descriptor);
        throw ChannelError("this worker cannot read its own start time");
    }
    std::unique_ptr<ServiceChannel> channel(new ServiceChannel(fd, settings, service, descriptor));
    channel->piece_bytes_ = piece_bytes;
    util::egress::Configure(std::move(egress), std::move(discovery_interface));
    util::listeners::Configure(std::move(listeners));
    util::listeners::SetOpenvinoDevice(openvino_device);
    util::secrets::Install(secret_key);
    util::media::InstallKey(media_key);
    util::media::SetRetentionDays(retention_days);
    std::fill(secret_key.begin(), secret_key.end(), '\0');
    std::fill(media_key.begin(), media_key.end(), '\0');
    auto* reporting = channel.get();
    util::egress::SetSink([reporting](std::string_view kind, const std::string& host, std::uint64_t uses) {
        reporting->SendMessage(
            kUnsolicitedRequest,
            Json{{"type", "egress"}, {"kind", kind}, {"host", host}, {"uses", uses}}.dump());
    });
    util::host::Install([reporting](const Json& change, std::optional<std::uint64_t> serving) {
        return reporting->AskHost(change, serving);
    });
    channel->SendMessage(
        kUnsolicitedRequest,
        Json{{"type", "started"},
             {"version", kProtocolVersion},
             {"worker",
              {{"process_id", static_cast<std::uint32_t>(getpid())}, {"creation_stamp", *own_stamp}}},
             {"chip", std::string(util::kModelChip)}}
            .dump());
    auto* watched          = channel.get();
    channel->watch_thread_ = std::thread(
        [watched, exit_callback = std::move(on_service_exit)]() { watched->WatchService(exit_callback); });
    channel->ReceiveModels();
    return channel;
}

std::vector<util::HandedModel> ServiceChannel::TakeModels() {
    return std::move(models_);
}

void ServiceChannel::ReceiveModels() {
    const PacketLimits limits{64 * 1024, 1};
    std::vector<util::HandedModel> models;
    while (true) {
        Packet packet;
        try {
            if (ReadPacket(fd_, limits, packet) == ReadStatus::kClosed) {
                throw ChannelError("the channel closed before the models were handed over");
            }
        } catch (const FrameError& error) {
            throw ChannelError(std::string("the models could not be read: ") + error.what());
        }
        const auto message = Json::parse(packet.message, nullptr, false);
        std::string type;
        try {
            if (packet.request != kUnsolicitedRequest || !packet.parts.empty()) {
                throw std::invalid_argument("a model message carries a request number or a body");
            }
            type = TextField(message, "type");
            if (type == "model") {
                if (!HasOnlyKeys(message, {"type", "role", "digest", "version", "signer"}) ||
                    !packet.descriptors.empty()) {
                    throw std::invalid_argument("a model message has unknown fields or a descriptor");
                }
                if (models.size() >= util::kMaxHandedModels) {
                    throw std::invalid_argument("more models arrived than a worker takes");
                }
                if (!models.empty() && models.back().model.fd < 0) {
                    throw std::invalid_argument("a model arrived before the last one's files");
                }
                util::HandedModel model;
                model.role    = TextField(message, "role");
                model.digest  = TextField(message, "digest");
                model.version = NumberField(message, "version");
                model.signer  = TextField(message, "signer");
                models.push_back(std::move(model));
            } else if (type == "model_file") {
                if (!HasOnlyKeys(message, {"type", "name", "bytes"}) || packet.descriptors.size() != 1) {
                    throw std::invalid_argument(
                        "a model file has unknown fields or not exactly one descriptor");
                }
                if (models.empty()) {
                    throw std::invalid_argument("a model file arrived for no model");
                }
                // config.json, the model file, then the model's other files
                // (specs/0041, VMF-4).
                auto& model = models.back();
                if (model.model.fd >= 0 && model.others.size() + 1 >= util::kMaxModelDataFiles) {
                    throw std::invalid_argument("more files arrived for a model than it may hold");
                }
                auto& file = model.config.fd < 0  ? model.config
                             : model.model.fd < 0 ? model.model
                                                  : model.others.emplace_back();
                file.name  = TextField(message, "name");
                file.bytes = NumberField(message, "bytes");
                file.fd    = packet.descriptors.front().Release();
            } else if (type == "models_end") {
                if (!HasOnlyKeys(message, {"type"}) || !packet.descriptors.empty()) {
                    throw std::invalid_argument("the end of the models has unknown fields or a descriptor");
                }
                if (!models.empty() && models.back().model.fd < 0) {
                    throw std::invalid_argument("the models ended before the last one's files");
                }
                break;
            } else {
                throw std::invalid_argument("a " + type + " message arrived before the models ended");
            }
        } catch (const std::exception& error) {
            for (auto& model : models) {
                util::CloseHandedFiles(model);
            }
            throw ChannelError(std::string("the model handover is not valid: ") + error.what());
        }
    }

    // A handed model this build cannot use stops the start: the service keeps
    // the worker down rather than run it without that model (VMT-8, VMT-9).
    Json refusals = Json::array();
    for (auto& model : models) {
        auto reason = util::CheckHandedModel(model);
        for (const auto& other : models) {
            if (reason.empty() && &other != &model && !other.algorithm_code.empty() &&
                other.algorithm_code == model.algorithm_code) {
                reason = "another handed model has the algorithm code " + model.algorithm_code;
            }
        }
        if (!reason.empty()) {
            refusals.push_back(Json{{"digest", model.digest}, {"reason", reason}});
        }
    }
    if (!refusals.empty()) {
        SendMessage(kUnsolicitedRequest, Json{{"type", "models_refused"}, {"refusals", refusals}}.dump());
        for (auto& model : models) {
            util::CloseHandedFiles(model);
        }
        throw ChannelError("the service handed over models this build refuses");
    }
    SendMessage(kUnsolicitedRequest, Json{{"type", "models_accepted"}}.dump());
    models_ = std::move(models);
}

void ServiceChannel::WatchService(ServiceExit on_service_exit) {
    while (!stopping_.load(std::memory_order_acquire)) {
        pollfd watched{service_descriptor_, POLLIN, 0};
        const int ready = poll(&watched, 1, settings_.service_watch_interval_ms);
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        util::egress::FlushDue();
        if (ready != 0) {
            LOG_WARN("{}", "The service has exited or can no longer be watched, so the worker exits");
            on_service_exit();
            return;
        }
    }
}

void ServiceChannel::Write(const Packet& packet) {
    std::lock_guard<std::mutex> lock(write_mutex_);
    try {
        WritePacket(fd_, packet);
    } catch (const FrameError& error) {
        LOG_ERRO("The channel to the service failed: {}", error.what());
        RequestStop();
    }
}

void ServiceChannel::SendMessage(std::uint64_t request, const std::string& message,
                                 std::vector<std::string> parts) {
    Packet packet;
    packet.request = request;
    packet.message = message;
    packet.parts   = std::move(parts);
    Write(packet);
}

void ServiceChannel::SendFailed(std::uint64_t request, const char* reason) {
    SendMessage(request, Json{{"type", "failed"}, {"reason", reason}}.dump());
}

void ServiceChannel::SendAnswer(std::uint64_t request, int status, const std::string& json) {
    SendMessage(request, Json{{"type", "answer"}, {"status", status}}.dump(), {json});
}

void ServiceChannel::ReportReady() {
    SendMessage(kUnsolicitedRequest, Json{{"type", "ready"}}.dump());
}

void ServiceChannel::SendEvent(const std::string& json) {
    SendMessage(kUnsolicitedRequest, Json{{"type", "event"}}.dump(), {json});
}

void ServiceChannel::RequestStop() {
    stopping_.store(true, std::memory_order_release);
    shutdown(fd_, SHUT_RD);
    { std::lock_guard<std::mutex> lock(streams_mutex_); }
    streams_changed_.notify_all();
    EndHostWaits();
}

void ServiceChannel::ReceiveStreamControl(std::uint64_t request, const std::string& type,
                                          const Json& message) {
    std::uint64_t pieces = 0;
    if (type == "credit") {
        if (!HasOnlyKeys(message, {"type", "pieces"})) {
            throw std::invalid_argument("the credit has unknown fields");
        }
        pieces = NumberField(message, "pieces");
        if (pieces == 0 || pieces > kMaxCreditGrant) {
            throw std::invalid_argument("the credit grants no pieces or more than a window");
        }
    } else if (!HasOnlyKeys(message, {"type"})) {
        throw std::invalid_argument("the cancel has unknown fields");
    }
    std::lock_guard<std::mutex> lock(streams_mutex_);
    const auto stream = streams_.find(request);
    // Credit or a cancel that crosses the stream's end on the channel is
    // expected and changes nothing.
    if (stream == streams_.end()) {
        return;
    }
    stream->second.credit += pieces;
    stream->second.cancelled = stream->second.cancelled || type == "cancel";
    streams_changed_.notify_all();
}

bool ServiceChannel::Serve(const DispatcherFactory& make_dispatcher) {
    std::vector<std::thread> workers;
    workers.reserve(settings_.request_threads);
    for (std::size_t index = 0; index < settings_.request_threads; ++index) {
        std::shared_ptr<IRequestDispatcher> dispatcher = make_dispatcher();
        if (!dispatcher) {
            throw ChannelError("the request dispatcher factory returned nothing");
        }
        workers.emplace_back([this, dispatcher]() { RunJobs(*dispatcher); });
    }

    bool orderly = false;
    const PacketLimits limits{settings_.max_packet_bytes, 2};
    while (!stopping_.load(std::memory_order_acquire)) {
        Packet packet;
        try {
            if (ReadPacket(fd_, limits, packet) == ReadStatus::kClosed) {
                LOG_WARN("{}", "The service closed the channel");
                break;
            }
        } catch (const FrameError& error) {
            LOG_ERRO("The service's channel broke: {}", error.what());
            break;
        }
        if (!packet.descriptors.empty()) {
            LOG_ERRO("{}", "The service sent a descriptor with a request, which no request carries");
            break;
        }
        const auto message = Json::parse(packet.message, nullptr, false);
        const auto type_it = message.is_object() ? message.find("type") : message.end();
        if (type_it == message.end() || !type_it->is_string()) {
            LOG_ERRO("{}", "The service sent a message with no type");
            break;
        }
        const auto type = type_it->get<std::string>();
        if (type == "shutdown" && packet.request == kUnsolicitedRequest && HasOnlyKeys(message, {"type"})) {
            orderly = true;
            break;
        }
        if (type == "host_done" && packet.request == kUnsolicitedRequest && packet.parts.empty()) {
            try {
                ReceiveHostDone(message);
            } catch (const std::exception& error) {
                LOG_ERRO("The service sent a host answer that cannot be read: {}", error.what());
                break;
            }
            continue;
        }
        if ((type == "credit" || type == "cancel") && packet.request != kUnsolicitedRequest &&
            packet.parts.empty()) {
            try {
                ReceiveStreamControl(packet.request, type, message);
            } catch (const std::exception& error) {
                LOG_ERRO("The service sent a stream message that cannot be read: {}", error.what());
                break;
            }
            continue;
        }
        if ((type != "request" && type != "media" && type != "live") || packet.request == kUnsolicitedRequest) {
            LOG_ERRO("The service sent an unexpected {} message", type);
            break;
        }
        auto job     = std::make_unique<Job>();
        job->request = packet.request;
        try {
            if (type == "request") {
                if (!HasOnlyKeys(message, {"type", "route", "method", "caller", "body_type", "content_type",
                                           "upload"}) ||
                    !HasOnlyKeys(message.at("caller"), {"id", "kind"}) || packet.parts.size() != 1) {
                    throw std::invalid_argument("the request has unknown fields or no body");
                }
                job->route        = TextField(message, "route");
                job->method       = TextField(message, "method");
                job->caller_id    = TextField(message.at("caller"), "id");
                job->body_type    = TextField(message, "body_type");
                job->content_type = TextField(message, "content_type");
                const auto kind   = TextField(message.at("caller"), "kind");
                if ((job->method != "post" && job->method != "put") ||
                    (kind != "person" && kind != "program") ||
                    (job->body_type != "json" && job->body_type != "multipart" &&
                     job->body_type != "octet_stream")) {
                    throw std::invalid_argument(
                        "the request has an unknown method, caller kind or body type");
                }
                const auto upload = message.find("upload");
                if (upload != message.end() && !upload->is_null()) {
                    if (!HasOnlyKeys(*upload, {"id", "offset"})) {
                        throw std::invalid_argument("the upload position has unknown fields");
                    }
                    job->upload_id     = TextField(*upload, "id");
                    job->upload_offset = TextField(*upload, "offset");
                }
                job->body = std::move(packet.parts.front());
            } else if (type == "live") {
                if (!HasOnlyKeys(message, {"type", "channel", "algorithm"}) || !packet.parts.empty()) {
                    throw std::invalid_argument("the live request has unknown fields or a body");
                }
                job->live      = true;
                job->channel   = TextField(message, "channel");
                job->algorithm = TextField(message, "algorithm");
            } else {
                if (!HasOnlyKeys(message, {"type", "directory", "path", "range"}) || !packet.parts.empty()) {
                    throw std::invalid_argument("the media request has unknown fields or a body");
                }
                job->media     = true;
                job->directory = TextField(message, "directory");
                job->path      = TextField(message, "path");
                job->range     = RangeField(message);
            }
        } catch (const std::exception& error) {
            LOG_ERRO("The service sent a request that cannot be read: {}", error.what());
            SendFailed(packet.request, "malformed");
            continue;
        }
        bool queued = false;
        {
            std::lock_guard<std::mutex> lock(jobs_mutex_);
            if (jobs_.size() < settings_.request_queue) {
                jobs_.push_back(std::move(job));
                queued = true;
            }
        }
        if (queued) {
            jobs_ready_.notify_one();
        } else {
            SendFailed(packet.request, "busy");
        }
    }

    // No answer can arrive any more for a host change still waiting.
    EndHostWaits();
    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        jobs_closed_ = true;
        jobs_.clear();
    }
    jobs_ready_.notify_all();
    for (auto& worker : workers) {
        worker.join();
    }
    stopping_.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lock(streams_mutex_);
    streams_changed_.notify_all();
    streams_changed_.wait(lock, [this]() { return running_streams_ == 0; });
    return orderly;
}

void ServiceChannel::RunJobs(IRequestDispatcher& dispatcher) {
    while (true) {
        std::unique_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(jobs_mutex_);
            jobs_ready_.wait(lock, [this]() { return jobs_closed_ || !jobs_.empty(); });
            if (jobs_closed_) {
                return;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        try {
            Handle(dispatcher, *job);
        } catch (const std::exception& error) {
            LOG_ERRO("A request to {} failed: {}",
                     job->media  ? std::string("media")
                     : job->live ? std::string("live view")
                                 : job->route,
                     error.what());
            SendAnswer(job->request, 500,
                       ErrorBody("INTERNAL_ERROR", "The request failed inside the worker"));
        }
    }
}

util::host::Outcome ServiceChannel::AskHost(const Json& change, std::optional<std::uint64_t> serving) {
    // The service answers within its own 30-second deadline for the helper;
    // a little more covers the channel both ways.
    constexpr auto kAnswerDeadline = std::chrono::seconds(40);
    std::uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> lock(host_mutex_);
        if (host_closed_) {
            return {false, "the service channel is closing"};
        }
        ticket = next_host_ticket_++;
        host_waits_[ticket];
    }
    SendMessage(kUnsolicitedRequest, Json{{"type", "host"},
                                          {"ticket", ticket},
                                          {"serving", serving ? Json(*serving) : Json(nullptr)},
                                          {"change", change}}
                                         .dump());
    std::unique_lock<std::mutex> lock(host_mutex_);
    const bool answered = host_answered_.wait_for(
        lock, kAnswerDeadline, [this, ticket] { return host_closed_ || host_waits_.at(ticket).has_value(); });
    auto outcome = host_waits_.at(ticket);
    host_waits_.erase(ticket);
    if (outcome) {
        return *outcome;
    }
    return {false, answered ? "the service channel closed before the host change was answered"
                            : "the service did not answer the host change"};
}

void ServiceChannel::ReceiveHostDone(const Json& message) {
    if (!HasOnlyKeys(message, {"type", "ticket", "error"})) {
        throw std::invalid_argument("the host answer has unknown fields");
    }
    const auto ticket = NumberField(message, "ticket");
    const auto& error = message.at("error");
    if (!error.is_null() && !error.is_string()) {
        throw std::invalid_argument("the host answer's error is not text");
    }
    std::lock_guard<std::mutex> lock(host_mutex_);
    const auto wait = host_waits_.find(ticket);
    if (wait == host_waits_.end() || wait->second) {
        throw std::invalid_argument("the host answer names no change that waits");
    }
    wait->second = error.is_null() ? util::host::Outcome{true, ""}
                                   : util::host::Outcome{false, error.get<std::string>()};
    host_answered_.notify_all();
}

void ServiceChannel::EndHostWaits() {
    std::lock_guard<std::mutex> lock(host_mutex_);
    host_closed_ = true;
    host_answered_.notify_all();
}

void ServiceChannel::Handle(IRequestDispatcher& dispatcher, Job& job) {
    // A host change made while serving this request is recorded against its
    // caller by the service (specs/0039, HHL-5).
    util::host::ServingScope serving(job.request);
    if (job.live) {
        HandleLive(job);
    } else if (job.media) {
        HandleMedia(job);
    } else {
        HandleRequest(dispatcher, job);
    }
}

void ServiceChannel::HandleRequest(IRequestDispatcher& dispatcher, Job& job) {
    RequestDispatchContext context;
    context.uri           = job.route;
    context.principal     = job.caller_id;
    context.http_method   = job.method == "put" ? "PUT" : "POST";
    context.upload_id     = job.upload_id;
    context.upload_offset = job.upload_offset;
    context.transport     = RequestTransport::kServiceChannel;

    std::string body;
    std::string staging_directory;
    if (job.body_type == "multipart") {
        const auto boundary = http::ParseMultipartBoundary(job.content_type);
        if (!boundary) {
            SendAnswer(job.request, 400,
                       ErrorBody("INVALID_BODY", "The multipart body has no valid boundary"));
            return;
        }
        staging_directory = path::GetUploadTmpPath();
        if (staging_directory.empty()) {
            SendAnswer(job.request, 500, ErrorBody("INTERNAL_ERROR", "The upload directory is unavailable"));
            return;
        }
        http::MultipartLimits limits;
        limits.max_file_bytes = job.body.size();
        auto* buffer          = evbuffer_new();
        if (buffer == nullptr || evbuffer_add(buffer, job.body.data(), job.body.size()) != 0) {
            if (buffer != nullptr) {
                evbuffer_free(buffer);
            }
            util::RemovePath(staging_directory);
            SendAnswer(job.request, 500, ErrorBody("INTERNAL_ERROR", "The body could not be buffered"));
            return;
        }
        auto parsed =
            http::MultipartStreamParser(*boundary, limits).ParseToFile(buffer, [&staging_directory]() {
                return staging_directory + "/" + util::GenerateUUID();
            });
        evbuffer_free(buffer);
        if (!parsed.ok || !util::EncodeJson(parsed.fields, body)) {
            util::RemovePath(staging_directory);
            const int status = parsed.error == http::MultipartParseError::kPayloadTooLarge ? 413
                               : parsed.error == http::MultipartParseError::kIo            ? 500
                                                                                           : 400;
            SendAnswer(job.request, status,
                       ErrorBody("INVALID_BODY", "The multipart body could not be read"));
            return;
        }
        context.multipart_file_path = std::move(parsed.uploaded_path);
        context.multipart_file_name = std::move(parsed.uploaded_name);
        context.multipart_file_size = parsed.uploaded_size;
    } else {
        body = std::move(job.body);
    }

    RequestDispatchResponse response;
    const bool admitted = dispatcher.DispatchRequestResponse(context, body, response);
    if (!staging_directory.empty()) {
        util::RemovePath(staging_directory);
    }
    if (!admitted) {
        SendAnswer(job.request, dispatcher.SupportsRoute(job.route) ? 400 : 404, response.body);
        return;
    }
    if (response.file_path.empty()) {
        SendAnswer(job.request, 200, response.body);
        return;
    }
    const int file          = open(response.file_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    const auto delete_after = response.delete_file_after_send ? response.file_path : std::string();
    if (file < 0) {
        SendAnswer(job.request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file cannot be opened"));
        if (!delete_after.empty()) {
            util::RemovePath(delete_after);
        }
        return;
    }
    SendFile(job.request, file, response.file_name, std::nullopt, delete_after);
}

void ServiceChannel::HandleMedia(Job& job) {
    const auto components = SplitPath(job.path);
    bool acceptable       = MediaDirectories().count(job.directory) != 0;
    for (const auto& component : components) {
        acceptable = acceptable && IsSafeComponent(component);
    }
    if (!acceptable) {
        SendAnswer(job.request, 404, ErrorBody("NOT_FOUND", "No such media"));
        return;
    }
    ScopedFd directory(open(path::GetBaseDir().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    std::vector<std::string> directories{job.directory};
    directories.insert(directories.end(), components.begin(), components.end() - 1);
    for (const auto& name : directories) {
        if (directory.Get() < 0) {
            break;
        }
        directory.Reset(
            openat(directory.Get(), name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    }
    if (directory.Get() < 0) {
        SendAnswer(job.request, 404, ErrorBody("NOT_FOUND", "No such media"));
        return;
    }
    ScopedFd file(openat(directory.Get(), components.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    struct stat status {};
    if (file.Get() < 0 || fstat(file.Get(), &status) != 0 || !S_ISREG(status.st_mode)) {
        SendAnswer(job.request, 404, ErrorBody("NOT_FOUND", "No such media"));
        return;
    }
    SendFile(job.request, file.Release(), components.back(), job.range, std::string());
}

// Takes the descriptor and, when named, the temporary file to delete once the
// stream ends or is cancelled (specs/0038, VSA-7). A stream runs on its own
// thread so a slow caller never holds one of the request threads.
void ServiceChannel::SendFile(std::uint64_t request, int fd, const std::string& name,
                              const std::optional<ByteRange>& range, const std::string& delete_after) {
    const auto release = [fd, &delete_after]() {
        close(fd);
        if (!delete_after.empty()) {
            util::RemovePath(delete_after);
        }
    };
    struct stat status {};
    if (fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
        release();
        SendAnswer(request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file is not a regular file"));
        return;
    }
    // Alarm pictures and clips are sealed at rest; they stream as content
    // (specs/0040, VEV-3).
    std::shared_ptr<util::media::Reader> sealed;
    if (util::media::IsSealed(fd)) {
        try {
            sealed = std::make_shared<util::media::Reader>(fd);
        } catch (const std::exception& error) {
            release();
            LOG_ERRO("A sealed media file cannot be read: {}", error.what());
            SendAnswer(request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file cannot be opened"));
            return;
        }
    }
    const auto total     = sealed ? sealed->Size() : static_cast<std::uint64_t>(status.st_size);
    std::uint64_t offset = 0;
    std::uint64_t length = total;
    Json sent_range      = nullptr;
    if (range && total > 0) {
        if (range->suffix ? range->length == 0 : range->first >= total) {
            offset = total;
            length = 0;
        } else if (range->suffix) {
            length = std::min(range->length, total);
            offset = total - length;
        } else {
            offset = range->first;
            length = std::min(range->last.value_or(total - 1), total - 1) - offset + 1;
        }
        sent_range = Json{{"offset", offset}, {"total", total}};
    }
    {
        std::lock_guard<std::mutex> lock(streams_mutex_);
        if (running_streams_ >= settings_.max_streams || streams_.count(request) != 0) {
            release();
            SendFailed(request, "busy");
            return;
        }
        streams_.emplace(request, Stream{});
        ++running_streams_;
    }
    SendMessage(
        request,
        Json{{"type", "answer_start"}, {"name", name}, {"size", length}, {"range", sent_range}}.dump());
    std::thread([this, request, fd, offset, length, delete_after, sealed]() {
        try {
            StreamFile(request, fd, offset, length, sealed.get());
        } catch (const std::exception& error) {
            LOG_ERRO("A streamed file failed: {}", error.what());
            SendMessage(request, Json{{"type", "answer_end"}, {"sha256", nullptr}}.dump());
        }
        close(fd);
        if (!delete_after.empty()) {
            util::RemovePath(delete_after);
        }
        std::lock_guard<std::mutex> lock(streams_mutex_);
        streams_.erase(request);
        --running_streams_;
        streams_changed_.notify_all();
    }).detach();
}

void ServiceChannel::StreamFile(std::uint64_t request, int fd, std::uint64_t offset, std::uint64_t length,
                                util::media::Reader* sealed) {
    StreamHash hash;
    Packet packet;
    packet.request = request;
    packet.message = Json{{"type", "answer_piece"}}.dump();
    packet.parts.resize(1);
    auto& piece        = packet.parts.front();
    std::uint64_t sent = 0;
    bool complete      = true;
    while (complete && sent < length) {
        {
            std::unique_lock<std::mutex> lock(streams_mutex_);
            auto& stream       = streams_.at(request);
            const bool granted = streams_changed_.wait_for(
                lock, std::chrono::milliseconds(settings_.stream_credit_wait_ms), [&]() {
                    return stopping_.load(std::memory_order_acquire) || stream.cancelled || stream.credit > 0;
                });
            if (!granted || stopping_.load(std::memory_order_acquire) || stream.cancelled) {
                complete = false;
                break;
            }
            --stream.credit;
        }
        piece.resize(static_cast<std::size_t>(std::min(piece_bytes_, length - sent)));
        if (sealed != nullptr) {
            try {
                sealed->Read(offset + sent, piece.size(), piece);
            } catch (const std::exception& error) {
                LOG_ERRO("A sealed media file could not be read: {}", error.what());
                complete = false;
                break;
            }
        }
        std::size_t filled = sealed != nullptr ? piece.size() : 0;
        while (complete && filled < piece.size()) {
            const auto count = pread(fd, piece.data() + filled, piece.size() - filled,
                                     static_cast<off_t>(offset + sent + filled));
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count <= 0) {
                LOG_ERRO("A streamed file could not be read: {}",
                         count < 0 ? std::strerror(errno) : "it ended early");
                complete = false;
            } else {
                filled += static_cast<std::size_t>(count);
            }
        }
        if (!complete) {
            break;
        }
        hash.Update(piece);
        Write(packet);
        sent += piece.size();
    }
    if (stopping_.load(std::memory_order_acquire)) {
        return;
    }
    Json digest = nullptr;
    if (complete) {
        digest = hash.FinishHex();
    }
    SendMessage(request, Json{{"type", "answer_end"}, {"sha256", digest}}.dump());
}

namespace {
    /// What one live reader may hold before it is ended as behind
    /// (specs/0043, LIV-4): a few seconds of a 1080p preview.
    constexpr std::size_t kLiveReaderBytes = 4 * 1024 * 1024;
    constexpr auto kLiveWakeInterval       = std::chrono::milliseconds(100);

    const char* LiveEndName(LiveEnd reason) {
        switch (reason) {
            case LiveEnd::kBehind:
                return "behind";
            case LiveEnd::kCancelled:
                return "cancelled";
            case LiveEnd::kStopped:
            case LiveEnd::kNone:
                return "stopped";
        }
        return "stopped";
    }
}  // namespace

void ServiceChannel::SetLiveViews(std::shared_ptr<ILiveViews> live_views) {
    if (!live_views || live_views_) {
        throw std::logic_error("the service channel takes its live views once, and not empty");
    }
    live_views_ = std::move(live_views);
}

void ServiceChannel::HandleLive(Job& job) {
    if (!live_views_) {
        throw std::logic_error("a live request reached a channel without live views");
    }
    {
        std::lock_guard<std::mutex> lock(streams_mutex_);
        if (running_streams_ >= settings_.max_streams || streams_.count(job.request) != 0) {
            SendFailed(job.request, "busy");
            return;
        }
        streams_.emplace(job.request, Stream{});
        ++running_streams_;
    }
    auto release = [this, request = job.request]() {
        std::lock_guard<std::mutex> lock(streams_mutex_);
        streams_.erase(request);
        --running_streams_;
        streams_changed_.notify_all();
    };
    auto reader = std::make_shared<LiveFlvReader>(kLiveReaderBytes, [this]() { streams_changed_.notify_all(); });
    std::string failure;
    switch (live_views_->Watch(job.channel, job.algorithm, reader, failure)) {
        case LiveStart::kStarted:
            break;
        case LiveStart::kUnknown:
            release();
            SendAnswer(job.request, 404, ErrorBody("NOT_FOUND", "No such camera or running task"));
            return;
        case LiveStart::kBusy:
            release();
            SendFailed(job.request, "busy");
            return;
        case LiveStart::kFailed:
            release();
            SendAnswer(job.request, 500, ErrorBody("LIVE_VIEW_FAILED", failure));
            return;
    }
    SendMessage(job.request, Json{{"type", "live_start"}}.dump());
    std::thread([this, request = job.request, channel = job.channel, algorithm = job.algorithm, reader, release]() {
        const auto reason = StreamLive(request, *reader);
        live_views_->Unwatch(channel, algorithm, reader);
        if (!stopping_.load(std::memory_order_acquire)) {
            SendMessage(request, Json{{"type", "live_end"}, {"reason", LiveEndName(reason)}}.dump());
        }
        release();
    }).detach();
}

LiveEnd ServiceChannel::StreamLive(std::uint64_t request, LiveFlvReader& reader) {
    Packet packet;
    packet.request = request;
    packet.message = Json{{"type", "live_piece"}}.dump();
    packet.parts.resize(1);
    while (true) {
        {
            std::unique_lock<std::mutex> lock(streams_mutex_);
            auto& stream = streams_.at(request);
            streams_changed_.wait_for(lock, kLiveWakeInterval, [&]() {
                return stopping_.load(std::memory_order_acquire) || stream.cancelled ||
                       reader.Ended() != LiveEnd::kNone || (stream.credit > 0 && reader.HasPending());
            });
            if (stopping_.load(std::memory_order_acquire)) {
                return LiveEnd::kStopped;
            }
            if (stream.cancelled) {
                return LiveEnd::kCancelled;
            }
            if (reader.Ended() != LiveEnd::kNone) {
                return reader.Ended();
            }
            if (stream.credit == 0 || !reader.HasPending()) {
                continue;
            }
            --stream.credit;
        }
        packet.parts.front() = reader.Take(static_cast<std::size_t>(piece_bytes_));
        Write(packet);
    }
}

}  // namespace anet::vision::network::channel
