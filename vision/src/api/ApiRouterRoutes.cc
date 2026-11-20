// ApiRouterRoutes.cc — Route registration for ApiRouter.
// Split from ApiRouter.cc to reduce file size (DEBT-007).

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <map>
#include <optional>
#include <string_view>
#include <utility>

#include "api/ApiRouter.h"
#include "api/ApiRouterInternal.h"
#include "nlohmann/json.hpp"
#include "service/detail/ServiceRegistry.h"
#include "util/Egress.h"
#include "util/Listeners.h"
#include "util/Log.h"
#include "util/PathUtil.h"
#include "util/RefusedFeatures.h"

namespace anet::vision {
namespace {

    namespace fs = std::filesystem;

    std::optional<std::string_view> RefusalFor(const std::string& route) {
        static const std::map<std::string, std::string_view> kRefused{
            {"/gtw/vision/atomic/model/upload", refused::kModelBundles},
            {"/gtw/vision/atomic/model/add", refused::kModelBundles},
            {"/gtw/vision/atomic/model/importmodel", refused::kModelBundles},
            {"/gtw/vision/atomic/model/saveconfig", refused::kModelBundles},
            {"/gtw/vision/atomic/model/update", refused::kModelBundles},
            {"/gtw/vision/atomic/model/delete", refused::kModelBundles},
            {"/gtw/vision/atomic/model/exportconfig", refused::kModelBundles},
            {"/gtw/vision/system/installmodelauthorization", refused::kModelProtectionProvisioning},
            {"/gtw/vision/system/downloadmodelauthorizationrequest", refused::kModelProtectionProvisioning},
            {"/gtw/vision/system/upgrade", refused::kUpgrades},
            {"/gtw/vision/system/checkupgradespace", refused::kUpgrades},
            {"/gtw/vision/livestream/streamkeepalive", refused::kLiveStreamControl},
            {"/gtw/vision/livestream/streamstop", refused::kLiveStreamControl},
            {"/gtw/vision/system/ntpdate", refused::kHostChanges},
        };
        const auto it = kRefused.find(route);
        if (it != kRefused.end()) {
            return it->second;
        }
        // GB28181 answers only while the site has named its addresses
        // (specs/0044, GBR-2).
        if (route == "/gtw/vision/camera/gb28181manage" && !util::listeners::Gb28181Addresses()) {
            return refused::kGb28181Off;
        }
        return std::nullopt;
    }

    /// Routes whose only work is an outbound connection, refused with the
    /// kind's name while the site has it switched off (specs/0033, VEG-3).
    std::optional<util::egress::Kind> EgressKindOf(const std::string& route) {
        static const std::map<std::string, util::egress::Kind> kEgressRoutes{
            {"/gtw/vision/network/networkqualitycheck", util::egress::Kind::kPing},
            {"/gtw/vision/network/ipaccessiblecheck", util::egress::Kind::kPing},
            {"/gtw/vision/audio/testaudiodevice", util::egress::Kind::kAudioDevices},
            {"/gtw/vision/camera/onvifdiscover", util::egress::Kind::kOnvifDiscovery},
        };
        const auto it = kEgressRoutes.find(route);
        if (it == kEgressRoutes.end()) {
            return std::nullopt;
        }
        return it->second;
    }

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

    private:
        int fd_;
    };

    bool ResolveManagedTemporaryDownload(const std::string& candidate, std::string& resolved_path) {
        resolved_path.clear();
        std::error_code path_error;
        const auto root = fs::canonical(path::GetTemporaryDirPath(), path_error);
        if (path_error || root.empty()) {
            return false;
        }

        const fs::path requested(candidate);
        if (!requested.is_absolute() || !path::IsSafePathComponent(requested.filename().string()) ||
            requested.lexically_normal().parent_path() != root) {
            return false;
        }

        ScopedFd root_fd(open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
        if (root_fd.Get() < 0) {
            return false;
        }
        struct stat root_stat {};
        if (fstat(root_fd.Get(), &root_stat) != 0 || !S_ISDIR(root_stat.st_mode)) {
            return false;
        }

        // The data volume can be provisioned by the installation account while
        // the engine runs as another account (root in the packaged service).
        // Ownership of the final file, not the parent directory, is the trust
        // boundary. The HTTP streamer reopens the file with O_NOFOLLOW and
        // repeats the owner, link-count, and inode checks before sending it.
        const auto name = requested.filename().string();
        ScopedFd file_fd(openat(root_fd.Get(), name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
        if (file_fd.Get() < 0) {
            return false;
        }
        struct stat opened_stat {};
        if (fstat(file_fd.Get(), &opened_stat) != 0 || !S_ISREG(opened_stat.st_mode) ||
            opened_stat.st_uid != geteuid() || opened_stat.st_nlink != 1 || opened_stat.st_size <= 0) {
            return false;
        }

        struct stat named_stat {};
        if (fstatat(root_fd.Get(), name.c_str(), &named_stat, AT_SYMLINK_NOFOLLOW) != 0 ||
            named_stat.st_dev != opened_stat.st_dev || named_stat.st_ino != opened_stat.st_ino) {
            return false;
        }
        resolved_path = (root / name).string();
        return true;
    }

}  // namespace

void ApiRouter::RegisterModelRoutes() {
    // ── Model Management ──────────────────────────────────────────────────────
    // Routes that would change a model stay registered so the service's route
    // table still matches; RefusalFor answers them before any handler runs.
    const auto refused_route = [this](const char* path) {
        url_map_[util::ToLower(path)] = {
            kAuth, [](const std::string& /*jsonStr*/, std::error_condition& errc) {
                errc = util::ErrorEnum::RefusedUntilLaterSpec;
                return detail::ErroResult(std::string(refused::kModelBundles).c_str(), errc);
            }};
    };
    ROUTE("/gtw/vision/atomic/Model/", kAuth, model_handler_, Model, Page);
    refused_route("/gtw/vision/atomic/Model/Upload");
    ROUTE("/gtw/vision/atomic/Model/", kAuth, model_handler_, Model, List);
    refused_route("/gtw/vision/atomic/Model/Add");
    url_map_[util::ToLower("/gtw/vision/atomic/Model/UploadTemp")] = {
        kAuth,
        {},
        [this](const RequestDispatchContext& context, const std::string& jsonStr,
               std::error_condition& errc) {
            return detail::DispatchJsonWithContext<Model::MsgUploadTempSend, Model::MsgUploadTempRecv>(
                GetMessageFrom(), *model_handler_, context, jsonStr, errc);
        }};
    url_map_[util::ToLower("/gtw/vision/atomic/Model/CancelUpload")] = {
        kAuth,
        {},
        [this](const RequestDispatchContext& context, const std::string& jsonStr,
               std::error_condition& errc) {
            return detail::DispatchJsonWithContext<Model::MsgCancelUploadSend, Model::MsgCancelUploadRecv>(
                GetMessageFrom(), *model_handler_, context, jsonStr, errc);
        }};
    ROUTE("/gtw/vision/atomic/Model/", kAuth, model_handler_, Model, UploadCapabilities);
    ROUTE("/gtw/vision/atomic/Model/", kAuth, model_handler_, Model, GetConfig);
    refused_route("/gtw/vision/atomic/Model/SaveConfig");
    ROUTE("/gtw/vision/atomic/Model/", kAuth, model_handler_, Model, GetModelComponents);
    refused_route("/gtw/vision/atomic/Model/Delete");
    refused_route("/gtw/vision/atomic/Model/Update");
    refused_route("/gtw/vision/atomic/Model/ImportModel");
    refused_route("/gtw/vision/atomic/model/exportConfig");
}

void ApiRouter::RegisterScheduleRoutes() {
    // ── Schedule ──────────────────────────────────────────────────────
    ROUTE("/gtw/vision/schedule/", kAuth, schedule_handler_, Schedule, Add);
    ROUTE("/gtw/vision/schedule/", kAuth, schedule_handler_, Schedule, Update);
    ROUTE("/gtw/vision/schedule/", kAuth, schedule_handler_, Schedule, Page);
    ROUTE("/gtw/vision/schedule/", kAuth, schedule_handler_, Schedule, Delete);
    ROUTE("/gtw/vision/schedule/", kAuth, schedule_handler_, Schedule, SelectScheduleInfo);
}

void ApiRouter::RegisterEventRoutes() {
    // ── Event ──────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/Event/", kAuth, event_handler_, Event, Page);
    ROUTE("/gtw/vision/Event/", kAuth, event_handler_, Event, Delete);
    ROUTE("/gtw/vision/Event/", kAuth, event_handler_, Event, LayaReviewPage);
    ROUTE("/gtw/vision/Event/", kAuth, event_handler_, Event, ExportAlarm);
    ROUTE("/gtw/vision/Event/", kAuth, event_handler_, Event, QueryPassengerFlowNumber);
}

void ApiRouter::RegisterCameraRoutes() {
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, Gb28181Manage);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, OnvifInterfaces);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, OnvifDiscover);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, OnvifProbe);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, OnvifGet);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, OnvifSave);
    // ── Camera ──────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, Add);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, Update);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, Page);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, Delete);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, BatchDelete);
    ROUTE_CONTEXT("/gtw/vision/Camera/", kAuth, camera_handler_, camera, AddVideo);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, GetPicture);
    ROUTE("/gtw/vision/Camera/", kAuth, camera_handler_, camera, QueryUsbCameraList);
}

void ApiRouter::RegisterTaskRoutes() {
    // ── Task ──────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, ModifyParam);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, QueryParam);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, ModifyArea);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, QueryArea);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, ModifyStrategy);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, QueryStrategy);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, SwitchTask);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, BatchSwitchTask);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, QuerySwitch);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, SaveOrUpdate);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, SelectConfigByAlgorithmId);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, SelectAllAlgorithmInfo);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, ListChannel);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, ApplyParamsBatch);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, Delete);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, BatchDelete);
    ROUTE("/gtw/vision/Task/", kAuth, video_task_handler_, VideoTask, RunningDetail);
}

void ApiRouter::RegisterSystemRoutes() {
    // ── System ──────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryDeviceInfo);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryHardwareResource);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryTime);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, NTPDate);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyTime);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ResetPictureQuality);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetPictureQuality);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryPictureQuality);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ResetAlarmVideoDuration);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetAlarmVideoDuration);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryAlarmVideoDuration);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ResetDevRestartParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyDevRestartParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryDevRestartParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ResetSystem);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ExportFile);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, CheckUpgradeSpace);
    ROUTE_CONTEXT("/gtw/vision/System/", kAuth, system_handler_, System, Upgrade);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryModelAuthorization);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, DownloadModelAuthorizationRequest);
    file_download_routes_.insert(util::ToLower("/gtw/vision/System/DownloadModelAuthorizationRequest"));
    ROUTE_CONTEXT("/gtw/vision/System/", kAuth, system_handler_, System, InstallModelAuthorization);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QuerySystemLogo);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetSystemLogo);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryDeviceStatus);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyDebugMode);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryDebugMode);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyShiledActions);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryShiledActions);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ThreadDebugInfo);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryPopUpParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetPopUpParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryHttpInterfaceParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetHttpInterfaceParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryMqttAdapterParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetMqttAdapterParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryRunModeParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyRunModeParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryIotNetworkParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, ModifyIotNetworkParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryDocumentUrl);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, QueryResourceLimitParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, SetResourceLimitParam);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, DebugQuit);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, DebugSystemMem);
    ROUTE("/gtw/vision/System/", kAuth, system_handler_, System, Dict);
}

void ApiRouter::RegisterLibraryRoutes() {
    // ── Face Library ────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/Library/", kAuth, lib_handler_, Lib, ModifyFaceLib);
    ROUTE_CONTEXT("/gtw/vision/Library/", kAuth, lib_handler_, Lib, ModifyFacePicLib);
    ROUTE("/gtw/vision/Library/", kAuth, lib_handler_, Lib, QueryFaceLibInfo);
    ROUTE("/gtw/vision/Library/", kAuth, lib_handler_, Lib, DeleteFaceLib);
    ROUTE("/gtw/vision/Library/", kAuth, lib_handler_, Lib, QueryFaces);
    ROUTE("/gtw/vision/Library/", kAuth, lib_handler_, Lib, DeletePerson);

    // ── Body Library ────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, ModifyPersonLib);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, DeletePersonLib);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, QueryPersonLibInfo);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, QueryPersonPictures);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, AddLibPerson);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, BindTaskPersonLib);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, DeleteLibPerson);
    ROUTE_CONTEXT("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, DetectPerson);
    ROUTE("/gtw/vision/BodyLibrary/", kAuth, body_lib_handler_, BodyLib, GetPersonPicture);

    // ── Things Library ────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, ModifyThingsLib);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, DeleteThingsLib);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, QueryThingsLibInfo);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, QueryThingsPictures);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, GetThingsPicture);
    ROUTE_CONTEXT("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, AddLibThings);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, BindTaskThingsLib);
    ROUTE("/gtw/vision/ThingsLibrary/", kAuth, things_lib_handler_, ThingsLib, DeleteLibThings);
}

void ApiRouter::RegisterFileRoutes() {
    // ── File Import ──────────────────────────────────────────────────────
    ROUTE_CONTEXT("/gtw/vision/File/", kAuth, import_file_handler_, service, ImportFile);
    ROUTE("/gtw/vision/File/", kAuth, import_file_handler_, service, QueryImportStatus);
}

void ApiRouter::RegisterAudioRoutes() {
    // ── Audio ──────────────────────────────────────────────────────────
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, QueryAudioFile);
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, DeleteAudioFile);
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, ModifyAudioDevice);
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, QueryAudioDevice);
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, DeleteAudioDevice);
    ROUTE("/gtw/vision/Audio/", kAuth, audio_handler_, Audio, TestAudioDevice);
}

void ApiRouter::RegisterLinkageRoutes() {
    // ── Linkage ──────────────────────────────────────────────────────
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Storages);
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Add);
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Delete);
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Update);
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Page);
    ROUTE("/gtw/vision/AlarmStrage/", kAuth, linkage_handler_, Linkage, Switch);
}

void ApiRouter::RegisterLiveStreamRoutes() {
    // ── Live Stream ──────────────────────────────────────────────────────
    ROUTE("/gtw/vision/LiveStream/", kAuth, live_stream_handler_, LiveStream, RequestLiveStream);
    // Keep-alive and stop went with the pushed stream (specs/0043); they stay
    // registered so the console is answered with RefusalFor's reason rather
    // than an unknown route.
    for (const char* path : {"/gtw/vision/LiveStream/StreamKeepAlive", "/gtw/vision/LiveStream/StreamStop"}) {
        url_map_[util::ToLower(path)] = {
            kAuth, [](const std::string& /*jsonStr*/, std::error_condition& errc) {
                errc = util::ErrorEnum::RefusedUntilLaterSpec;
                return detail::ErroResult(std::string(refused::kLiveStreamControl).c_str(), errc);
            }};
    }
}

void ApiRouter::RegisterOnboardingRoutes() {
    // ── Onboarding Guide ──────────────────────────────────────────────────
    ROUTE("/gtw/vision/Onboarding/", kNoAuth, onboarding_handler_, Onboarding, Status);
    ROUTE("/gtw/vision/Onboarding/", kNoAuth, onboarding_handler_, Onboarding, Complete);
    ROUTE("/gtw/vision/Onboarding/", kAuth, onboarding_handler_, Onboarding, Reset);
}

bool ApiRouter::ResolveFileDownload(const std::string& json_response, RequestDispatchResponse& response) {
    auto doc = nlohmann::json::parse(json_response, nullptr, false);
    if (doc.is_object() && doc.contains("filePath") && doc["filePath"].is_string()) {
        const auto file_path = doc["filePath"].get<std::string>();
        std::string resolved_path;
        if (file_path.empty() || !ResolveManagedTemporaryDownload(file_path, resolved_path)) {
            LOG_WARN("{}", "Reject unmanaged download response path");
            return false;
        }

        std::string file_name = fs::path(resolved_path).filename().string();
        if (doc.contains("fileName") && doc["fileName"].is_string()) {
            const auto candidate_name = doc["fileName"].get<std::string>();
            if (path::IsSafePathComponent(candidate_name)) {
                file_name = candidate_name;
            }
        }

        response.file_path              = std::move(resolved_path);
        response.file_name              = std::move(file_name);
        response.delete_file_after_send = true;
        response.body.clear();
        return true;
    }
    return false;
}

bool ApiRouter::SupportsRoute(const std::string& interface) {
    auto it = url_map_.find(util::ToLower(interface));
    if (it == url_map_.end()) {
        return false;
    }
    return true;
}

RequestAdmission ApiRouter::InspectRequest(RequestDispatchContext& context, bool require_known_route) {
    if (!CallerAdmitted(context)) {
        return RequestAdmission::kUnauthorized;
    }
    if (require_known_route && url_map_.find(util::ToLower(context.uri)) == url_map_.end()) {
        return RequestAdmission::kRouteNotFound;
    }
    return RequestAdmission::kAllowed;
}

bool ApiRouter::DispatchRequest(const RequestDispatchContext& context, const std::string& message,
                                std::string& response) {
    std::error_condition errc = util::ErrorEnum::Success;

    RequestDispatchContext authorized_context = context;
    const auto admission                      = InspectRequest(authorized_context, true);
    if (RequestAdmission::kUnauthorized == admission) {
        errc     = util::ErrorEnum::AuthFailed;
        response = detail::ErroResult("Auth Failed", errc);
        return false;
    }
    if (RequestAdmission::kRouteNotFound == admission) {
        errc     = util::ErrorEnum::InterfaceNotSupport;
        response = detail::ErroResult("Interface Not Support", errc);
        return false;
    }

    const auto route = util::ToLower(context.uri);
    if (const auto refusal = RefusalFor(route)) {
        errc     = util::ErrorEnum::RefusedUntilLaterSpec;
        response = detail::ErroResult(std::string(*refusal).c_str(), errc);
        return true;
    }
    if (const auto kind = EgressKindOf(route); kind && !util::egress::Allowed(*kind)) {
        errc     = util::ErrorEnum::RefusedUntilLaterSpec;
        response = detail::ErroResult(util::egress::Refusal(*kind).c_str(), errc);
        return true;
    }
    auto it = url_map_.find(route);
    if (it->second.context_func) {
        response = it->second.context_func(authorized_context, message, errc);
    } else {
        response = it->second.func(message, errc);
    }
    return true;
}

bool ApiRouter::DispatchRequestResponse(const RequestDispatchContext& context, const std::string& message,
                                        RequestDispatchResponse& response) {
    if (!DispatchRequest(context, message, response.body)) {
        return false;
    }
    if (context.transport != RequestTransport::kServiceChannel ||
        file_download_routes_.count(util::ToLower(context.uri)) == 0) {
        return true;
    }
    const auto result = nlohmann::json::parse(response.body, nullptr, false);
    if (result.is_object() && result.value("resCode", kServerRspFailed) != kServerRspSuccess) {
        // Preserve business-policy failures such as DefaultCantBeExport. Only a
        // successful export is required to resolve to a managed attachment.
        return true;
    }
    if (!ResolveFileDownload(response.body, response)) {
        // A successful handler response may contain an internal temporary path.
        // Never return that path to the client when it cannot be converted into
        // a managed download.
        std::error_condition errc = util::ErrorEnum::FileOpenFailed;
        response.body             = detail::ErroResult("Export file is unavailable for download", errc);
    }
    return true;
}

bool ApiRouter::CallerAdmitted(const RequestDispatchContext& context) {
    return context.transport == RequestTransport::kServiceChannel && !context.principal.empty();
}

std::vector<std::string> ApiRouter::RegisteredRoutes() const {
    std::vector<std::string> routes;
    routes.reserve(url_map_.size());
    for (const auto& entry : url_map_) {
        routes.push_back(entry.first);
    }
    return routes;
}

MessageHandler& ApiRouter::Handler() {
    return *handler_;
}

}  // namespace anet::vision
