#include "network/channel/ServiceChannel.h"

#include <event2/buffer.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string_view>
#include <utility>

#include "network/http/MultipartStreamParser.h"
#include "nlohmann/json.hpp"
#include "util/FileUtil.h"
#include "util/HandedModels.h"
#include "util/JsonStructUtil.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/UuidUtil.h"

namespace anet::vision::network::channel {
namespace {

    using Json = nlohmann::json;

    constexpr std::uint64_t kUnsolicitedRequest = 0;
    constexpr PacketLimits kGreetingLimits{64 * 1024, 1};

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

    const std::set<std::string>& MediaDirectories() {
        static const std::set<std::string> kDirectories{"event",   "web",      "camera",
                                                        "weblogo", "audioMng", "weblibPic"};
        return kDirectories;
    }

}  // namespace

struct ServiceChannel::Job {
    std::uint64_t request{0};
    bool media{false};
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
};

ServiceChannel::ServiceChannel(int fd, ChannelSettings settings, ProcessIdentity service,
                               int service_descriptor)
    : fd_(fd), settings_(settings), service_(service), service_descriptor_(service_descriptor) {}

ServiceChannel::~ServiceChannel() {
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
    try {
        if (packet.request != kUnsolicitedRequest || !HasOnlyKeys(hello, {"type", "version", "service"}) ||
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
                if (models.empty() || models.back().model.fd >= 0) {
                    throw std::invalid_argument("a model file arrived for no model");
                }
                auto& model = models.back();
                auto& file  = model.config.fd < 0 ? model.config : model.model;
                file.name   = TextField(message, "name");
                file.bytes  = NumberField(message, "bytes");
                file.fd     = packet.descriptors.front().Release();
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
                for (auto* file : {&model.config, &model.model}) {
                    if (file->fd >= 0) {
                        close(file->fd);
                    }
                }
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
            for (auto* file : {&model.config, &model.model}) {
                close(file->fd);
            }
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
        if (ready != 0) {
            LOG_WARN("{}", "The service has exited or can no longer be watched, so the worker exits");
            on_service_exit();
            return;
        }
    }
}

void ServiceChannel::Write(const Packet& packet) {
    const auto encoded = EncodePacket(packet);
    std::lock_guard<std::mutex> lock(write_mutex_);
    try {
        WriteAll(fd_, encoded);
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
    SendMessage(request, Json{{"type", "answer"}, {"status", status}, {"file", nullptr}}.dump(), {json});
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
        if ((type != "request" && type != "media") || packet.request == kUnsolicitedRequest) {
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
            } else {
                if (!HasOnlyKeys(message, {"type", "directory", "path"}) || !packet.parts.empty()) {
                    throw std::invalid_argument("the media request has unknown fields or a body");
                }
                job->media     = true;
                job->directory = TextField(message, "directory");
                job->path      = TextField(message, "path");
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

    {
        std::lock_guard<std::mutex> lock(jobs_mutex_);
        jobs_closed_ = true;
        jobs_.clear();
    }
    jobs_ready_.notify_all();
    for (auto& worker : workers) {
        worker.join();
    }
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
            LOG_ERRO("A request to {} failed: {}", job->media ? std::string("media") : job->route,
                     error.what());
            SendAnswer(job->request, 500,
                       ErrorBody("INTERNAL_ERROR", "The request failed inside the worker"));
        }
    }
}

void ServiceChannel::Handle(IRequestDispatcher& dispatcher, Job& job) {
    if (job.media) {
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
    const ScopedFd file(open(response.file_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    if (file.Get() < 0) {
        SendAnswer(job.request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file cannot be opened"));
    } else {
        SendFile(job.request, file.Get(), response.file_name);
    }
    if (response.delete_file_after_send) {
        util::RemovePath(response.file_path);
    }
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
    const ScopedFd file(
        openat(directory.Get(), components.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    struct stat status {};
    if (file.Get() < 0 || fstat(file.Get(), &status) != 0 || !S_ISREG(status.st_mode)) {
        SendAnswer(job.request, 404, ErrorBody("NOT_FOUND", "No such media"));
        return;
    }
    SendFile(job.request, file.Get(), components.back());
}

void ServiceChannel::SendFile(std::uint64_t request, int fd, const std::string& name) {
    struct stat status {};
    if (fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
        SendAnswer(request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file is not a regular file"));
        return;
    }
    const auto size = static_cast<std::uint64_t>(status.st_size);
    if (size > settings_.max_answer_file_bytes) {
        SendAnswer(request, 413, ErrorBody("FILE_TOO_LARGE", "The file is larger than an answer may carry"));
        return;
    }
    std::string bytes(static_cast<std::size_t>(size), '\0');
    std::size_t filled = 0;
    while (filled < bytes.size()) {
        const auto count =
            pread(fd, bytes.data() + filled, bytes.size() - filled, static_cast<off_t>(filled));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            SendAnswer(request, 500, ErrorBody("INTERNAL_ERROR", "The answer's file could not be read"));
            return;
        }
        filled += static_cast<std::size_t>(count);
    }
    SendMessage(request, Json{{"type", "answer"}, {"status", 200}, {"file", {{"name", name}}}}.dump(),
                {std::move(bytes)});
}

}  // namespace anet::vision::network::channel
