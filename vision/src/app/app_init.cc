#include "service/management/ManagementService.h"
// app_init — app_init implementation.

#include <cassert>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <utility>

#include "RuntimePathsConfig.h"
#include "api/ApiRouter.h"
#include "app/AppConstants.h"
#include "app/app_init.h"
#include "media/IOsdTextRenderer.h"
#include "media/OsdTextRenderer.h"
#include "service/ai/impl/InferPoolServiceImpl.h"
#include "service/ai/impl/LlmInferServiceImpl.h"
#include "service/ai/impl/NativeVisualBackend.h"
#include "service/ai/impl/VisualAuditServiceImpl.h"
#include "service/ai/impl/VisualDecisionServiceImpl.h"
#include "service/ai/impl/VisualQuestionServiceImpl.h"
#include "service/algorithm/IAlgorithmCrud.h"
#include "service/algorithm/IAlgorithmLayout.h"
#include "service/algorithm/IAlgorithmQuery.h"
#include "service/algorithm/IAlgorithmService.h"
#include "service/algorithm/impl/ActionServiceImpl.h"
#include "service/algorithm/impl/AlgorithmServiceImpl.h"
#include "service/camera/ICameraChannelQuery.h"
#include "service/camera/ICameraDeviceCrud.h"
#include "service/camera/ICameraTaskConfig.h"
#include "service/camera/impl/CameraServiceImpl.h"
#include "service/detail/ServiceRegistry.h"
#include "service/event/IAlarmPushService.h"
#include "service/event/IEventNotifier.h"
#include "service/event/impl/AlarmPushServiceImpl.h"
#include "service/event/impl/AlarmRecordServiceImpl.h"
#include "service/event/impl/EventNotifierImpl.h"
#include "service/face/IArticlesReidDaoService.h"
#include "service/face/IBodyLibService.h"
#include "service/face/IFaceFeature.h"
#include "service/face/IFaceImport.h"
#include "service/face/IFaceLibRepo.h"
#include "service/face/IFaceLibService.h"
#include "service/face/IPersonDaoService.h"
#include "service/face/IPersonRecogDaoService.h"
#include "service/face/IPersonRepo.h"
#include "service/face/impl/ArticlesReidDaoServiceImpl.h"
#include "service/face/impl/BodyLibServiceImpl.h"
#include "service/face/impl/FaceLibServiceImpl.h"
#include "service/face/impl/PersonDaoServiceImpl.h"
#include "service/face/impl/PersonRecogDaoServiceImpl.h"
#include "service/gb28181/IGb28181SourceService.h"
#include "service/gb28181/impl/Gb28181ManagementImpl.h"
#include "service/gb28181/impl/Gb28181SourceServiceImpl.h"
#include "service/infra/IDbService.h"
#include "service/infra/ILinkageService.h"
#include "service/infra/impl/DbServiceImpl.h"
#include "service/infra/impl/LinkageServiceImpl.h"
#include "service/infra/impl/MemoryPoolServiceImpl.h"
#include "service/infra/impl/StorageCleanServiceImpl.h"
#include "service/media/IPicTaskDetect.h"
#include "service/media/IPicTaskLifecycle.h"
#include "service/media/IPicTaskQuery.h"
#include "service/media/IVideoFrameCodec.h"
#include "service/media/IVideoFrameOSD.h"
#include "service/media/IVideoFrameService.h"
#include "service/media/IVideoFrameTransform.h"
#include "service/media/impl/AudioServiceImpl.h"
#include "service/media/impl/LiveStreamServiceImpl.h"
#include "service/media/impl/PicTaskServiceImpl.h"
#include "service/media/impl/VideoFrameServiceImpl.h"
#include "service/model/IModelPathMapping.h"
#include "service/model/IModelQuery.h"
#include "service/model/IModelService.h"
#include "service/model/impl/ModelServiceImpl.h"
#include "service/modelguard/IModelAuthorizationService.h"
#include "service/modelguard/impl/ModelAuthorizationServiceImpl.h"
#include "service/network/IHttpLifecycle.h"
#include "service/network/IMqttLifecycle.h"
#include "service/network/INetworkConfig.h"
#include "service/network/impl/AuthServiceImpl.h"
#include "service/network/impl/ClientMessageServiceImpl.h"
#include "service/network/impl/DeviceDiscoveryServiceImpl.h"
#include "service/network/impl/HttpClientImpl.h"
#include "service/network/impl/HttpLifecycleServiceImpl.h"
#include "service/network/impl/MqttLifecycleServiceImpl.h"
#include "service/network/impl/NetworkConfigServiceImpl.h"
#include "service/onboarding/IOnboardingService.h"
#include "service/onboarding/impl/OnboardingServiceImpl.h"
#include "service/onvif/impl/OnvifServiceImpl.h"
#include "service/path/IUploadStagingService.h"
#include "service/path/impl/FileServiceImpl.h"
#include "service/path/impl/UploadStagingServiceImpl.h"
#include "service/system/IConfigNetworkService.h"
#include "service/system/IConfigReadService.h"
#include "service/system/IConfigWriteService.h"
#include "service/system/IDeviceHardware.h"
#include "service/system/IDeviceInfoService.h"
#include "service/system/IHardwareQuery.h"
#include "service/system/IMemoryDiag.h"
#include "service/system/IOverviewConfig.h"
#include "service/system/ITimerRestartService.h"
#include "service/system/impl/AppInfoServiceImpl.h"
#include "service/system/impl/DeviceInfoServiceImpl.h"
#include "service/system/impl/HardwareQueryUtil.h"
#include "service/system/impl/SystemOperationServiceImpl.h"
#include "service/system/impl/SystemServiceImpl.h"
#include "service/system/impl/TimeServiceImpl.h"
#include "service/system/impl/TimerRestartServiceImpl.h"
#include "service/system/impl/WatchDogServiceImpl.h"
#include "service/task/ITaskChannel.h"
#include "service/task/ITaskLifecycle.h"
#include "service/task/ITaskQuery.h"
#include "service/task/ITaskService.h"
#include "service/task/impl/ScheduleServiceImpl.h"
#include "service/task/impl/TaskServiceImpl.h"
#include "util/EnvUtil.h"
#include "util/Log.h"
#include "util/NnBackendConstants.h"
#include "util/PathUtil.h"
#include "util/ProcessShutdown.h"

namespace anet::vision::app {

void SwDevicePreInit() {
    anet::vision::path::OverrideRootPaths(
        anet::vision::util::GetEnvOrDefault("ANET_VISION_DATA_DIR", anet::vision::runtime::kDefaultDataDir),
        anet::vision::util::GetEnvOrDefault("ANET_VISION_APP_DATA_DIR", anet::vision::runtime::kDefaultAppDataDir));
    anet::vision::path::Init();
}

static void RegisterInfrastructureServices() {
    auto& registry = anet::vision::service::ServiceRegistry::Instance();

    registry.Register<anet::vision::service::IFileService>(std::make_unique<anet::vision::service::FileServiceImpl>());
    registry.Register<anet::vision::service::IUploadStagingService>(
        std::make_unique<anet::vision::service::UploadStagingServiceImpl>());

    auto eventNotifier = std::make_unique<anet::vision::service::EventNotifierImpl>();
    registry.Register<anet::vision::service::IEventNotifier>(std::move(eventNotifier));

    registry.Register<anet::vision::service::MemoryPoolServiceImpl>(
        std::make_unique<anet::vision::service::MemoryPoolServiceImpl>());

    registry.Register<anet::vision::service::IStorageCleanService>(
        std::make_unique<anet::vision::service::StorageCleanServiceImpl>());

    registry.Register<anet::vision::service::IWatchDogService>(
        std::make_unique<anet::vision::service::WatchDogServiceImpl>());

    registry.Register<anet::vision::service::IDbService>(std::make_unique<anet::vision::service::DbServiceImpl>());

    // OSD TrueType text renderer (Source Han Sans) — must be registered before IVideoFrameService,
    // because VideoFrameServiceImpl → VideoFrameProc → VideoFrameProcSophon needs IOsdTextRenderer.
    registry.Register<anet::vision::media::IOsdTextRenderer>(std::make_unique<anet::vision::media::OsdTextRenderer>());

    registry.Register<anet::vision::service::IVideoFrameService>(
        std::make_unique<anet::vision::service::VideoFrameServiceImpl>());
    // ISP split: VideoFrameServiceImpl implements 3 narrow interfaces.
    // Register under IVideoFrameService (owning), then alias the sub-interfaces.
    auto& videoFrameImpl = registry.Get<anet::vision::service::IVideoFrameService>();
    registry.Set<anet::vision::service::IVideoFrameOSD>(
        static_cast<anet::vision::service::IVideoFrameOSD*>(&videoFrameImpl));
    registry.Set<anet::vision::service::IVideoFrameTransform>(
        static_cast<anet::vision::service::IVideoFrameTransform*>(&videoFrameImpl));
    registry.Set<anet::vision::service::IVideoFrameCodec>(
        static_cast<anet::vision::service::IVideoFrameCodec*>(&videoFrameImpl));

    registry.Register<anet::vision::service::ITaskService>(std::make_unique<anet::vision::service::TaskServiceImpl>());
    auto& taskImpl = registry.Get<anet::vision::service::ITaskService>();
    registry.Set<anet::vision::service::ITaskLifecycle>(static_cast<anet::vision::service::ITaskLifecycle*>(&taskImpl));
    registry.Set<anet::vision::service::ITaskQuery>(static_cast<anet::vision::service::ITaskQuery*>(&taskImpl));
    registry.Set<anet::vision::service::ITaskChannel>(static_cast<anet::vision::service::ITaskChannel*>(&taskImpl));

    registry.Register<anet::vision::service::IInferPoolService>(
        std::make_unique<anet::vision::service::InferPoolServiceImpl>());
    registry.Register<anet::vision::service::ILlmInferService>(
        std::make_unique<anet::vision::service::LlmInferServiceImpl>());

    // Preserve HTTP, MQTT, then network configuration construction order.
    // Registry shutdown destroys these services in the reverse order.
    registry.Register<anet::vision::service::IHttpLifecycle>(
        std::make_unique<anet::vision::service::HttpLifecycleServiceImpl>(
            []() { return std::make_unique<anet::vision::ApiRouter>(anet::vision::MessageFromType::MessageFromHttp); }));
    registry.Register<anet::vision::service::IMqttLifecycle>(
        std::make_unique<anet::vision::service::MqttLifecycleServiceImpl>(
            []() { return std::make_unique<anet::vision::ApiRouter>(anet::vision::MessageFromType::MessageFromMqtt); }));
    registry.Register<anet::vision::service::INetworkConfig>(
        std::make_unique<anet::vision::service::NetworkConfigServiceImpl>());

    registry.Register<anet::vision::service::IDeviceDiscoveryService>(
        std::make_unique<anet::vision::service::DeviceDiscoveryServiceImpl>());

    registry.Register<anet::vision::service::IHttpClient>(std::make_unique<anet::vision::service::HttpClientImpl>());
    registry.Register<anet::vision::service::IGb28181Management>(
        std::make_unique<anet::vision::service::Gb28181ManagementImpl>());
    registry.Register<anet::vision::service::IGb28181SourceService>(
        std::make_unique<anet::vision::service::Gb28181SourceServiceImpl>());
    registry.Register<anet::vision::service::IOnvifService>(std::make_unique<anet::vision::service::OnvifServiceImpl>());
}

static void RegisterBusinessServices() {
    auto& registry = anet::vision::service::ServiceRegistry::Instance();

    registry.Register<anet::vision::service::IAudioService>(std::make_unique<anet::vision::service::AudioServiceImpl>());
    registry.Register<anet::vision::service::ILinkageService>(
        std::make_unique<anet::vision::service::LinkageServiceImpl>());
    registry.Register<anet::vision::service::ICameraService>(std::make_unique<anet::vision::service::CameraServiceImpl>());
    // ISP split: CameraServiceImpl implements 3 narrow interfaces.
    // Register under ICameraService (owning), then alias the sub-interfaces.
    auto& cameraImpl = registry.Get<anet::vision::service::ICameraService>();
    registry.Set<anet::vision::service::ICameraDeviceCrud>(
        static_cast<anet::vision::service::ICameraDeviceCrud*>(&cameraImpl));
    registry.Set<anet::vision::service::ICameraTaskConfig>(
        static_cast<anet::vision::service::ICameraTaskConfig*>(&cameraImpl));
    registry.Set<anet::vision::service::ICameraChannelQuery>(
        static_cast<anet::vision::service::ICameraChannelQuery*>(&cameraImpl));

    registry.Register<anet::vision::service::IPicTaskService>(
        std::make_unique<anet::vision::service::PicTaskServiceImpl>());
    // ISP split: PicTaskServiceImpl implements 3 narrow interfaces.
    // Register under IPicTaskService (owning), then alias the sub-interfaces.
    auto& picTaskImpl = registry.Get<anet::vision::service::IPicTaskService>();
    registry.Set<anet::vision::service::IPicTaskLifecycle>(
        static_cast<anet::vision::service::IPicTaskLifecycle*>(&picTaskImpl));
    registry.Set<anet::vision::service::IPicTaskDetect>(static_cast<anet::vision::service::IPicTaskDetect*>(&picTaskImpl));
    registry.Set<anet::vision::service::IPicTaskQuery>(static_cast<anet::vision::service::IPicTaskQuery*>(&picTaskImpl));

    registry.Register<anet::vision::service::IAlgorithmService>(
        std::make_unique<anet::vision::service::AlgorithmServiceImpl>());
    // ISP split: AlgorithmServiceImpl implements 3 narrow interfaces.
    // Register under IAlgorithmService (owning), then alias the sub-interfaces.
    auto& algImpl = registry.Get<anet::vision::service::IAlgorithmService>();
    registry.Set<anet::vision::service::IAlgorithmQuery>(static_cast<anet::vision::service::IAlgorithmQuery*>(&algImpl));
    registry.Set<anet::vision::service::IAlgorithmCrud>(static_cast<anet::vision::service::IAlgorithmCrud*>(&algImpl));
    registry.Set<anet::vision::service::IAlgorithmLayout>(static_cast<anet::vision::service::IAlgorithmLayout*>(&algImpl));

    registry.Register<anet::vision::service::IDeviceInfoService>(
        std::make_unique<anet::vision::service::DeviceInfoServiceImpl>());
    auto& deviceInfo = registry.Get<anet::vision::service::IDeviceInfoService>();
    registry.Set<anet::vision::service::IDeviceHardware>(static_cast<anet::vision::service::IDeviceHardware*>(&deviceInfo));
    registry.Set<anet::vision::service::IHardwareQuery>(static_cast<anet::vision::service::IHardwareQuery*>(&deviceInfo));
    registry.Register<anet::vision::service::ITimeService>(std::make_unique<anet::vision::service::TimeServiceImpl>());
    // ISP split: SystemServiceImpl implements 3 narrow interfaces.
    // Register under IConfigReadService (owning), then alias the other two.
    // Use dynamic_cast to safely verify the implementation type at registration time.
    registry.Register<anet::vision::service::IConfigReadService>(
        std::make_unique<anet::vision::service::SystemServiceImpl>());
    auto* sysConfigPtr =
        dynamic_cast<anet::vision::service::SystemServiceImpl*>(&registry.Get<anet::vision::service::IConfigReadService>());
    assert(sysConfigPtr && "IConfigReadService must be backed by SystemServiceImpl");
    registry.Set<anet::vision::service::IConfigWriteService>(
        static_cast<anet::vision::service::IConfigWriteService*>(sysConfigPtr));
    registry.Set<anet::vision::service::IConfigNetworkService>(
        static_cast<anet::vision::service::IConfigNetworkService*>(sysConfigPtr));
    registry.Register<anet::vision::service::ISystemOperationService>(
        std::make_unique<anet::vision::service::SystemOperationServiceImpl>());
    registry.Register<anet::vision::service::IModelService>(std::make_unique<anet::vision::service::ModelServiceImpl>());
    registry.Register<anet::vision::service::IModelAuthorizationService>(
        std::make_unique<anet::vision::service::ModelAuthorizationServiceImpl>());
    auto& modelImpl = registry.Get<anet::vision::service::IModelService>();
    registry.Set<anet::vision::service::IModelQuery>(static_cast<anet::vision::service::IModelQuery*>(&modelImpl));
    registry.Set<anet::vision::service::IModelPathMapping>(
        static_cast<anet::vision::service::IModelPathMapping*>(&modelImpl));

    registry.Register<anet::vision::service::IAlarmRecordService>(
        std::make_unique<anet::vision::service::AlarmRecordServiceImpl>());

    registry.Register<anet::vision::service::IVisualAuditService>(
        std::make_unique<anet::vision::service::VisualAuditServiceImpl>(anet::vision::path::GetDbPath() + "/ied.db"));
    registry.Register<anet::vision::service::IVisualDecisionService>(
        std::make_unique<anet::vision::service::VisualDecisionServiceImpl>(
            anet::vision::service::VisualDecisionOptions{}, anet::vision::service::VisualDecisionServiceImpl::Transport{},
            &registry.Get<anet::vision::service::IVisualAuditService>(),
            anet::vision::service::NativeVisualInference(registry.Get<anet::vision::service::ILlmInferService>())));
    registry.Register<anet::vision::service::IVisualQuestionService>(
        std::make_unique<anet::vision::service::VisualQuestionServiceImpl>(
            anet::vision::service::VisualQuestionCompilerOptions{},
            anet::vision::service::VisualQuestionServiceImpl::Executor{},
            anet::vision::service::NativeVisualCompiler(registry.Get<anet::vision::service::ILlmInferService>())));

    registry.Register<anet::vision::service::IAlarmPushService>(
        std::make_unique<anet::vision::service::AlarmPushServiceImpl>());

    registry.Register<anet::vision::service::IAuthService>(std::make_unique<anet::vision::service::AuthServiceImpl>());
    registry.Register<anet::vision::service::IScheduleService>(
        std::make_unique<anet::vision::service::ScheduleServiceImpl>());
    registry.Register<anet::vision::service::IFaceLibService>(
        std::make_unique<anet::vision::service::FaceLibServiceImpl>());
    auto& faceLibImpl = registry.Get<anet::vision::service::IFaceLibService>();

    registry.Set<anet::vision::service::IFaceLibRepo>(static_cast<anet::vision::service::IFaceLibRepo*>(&faceLibImpl));
    registry.Set<anet::vision::service::IPersonRepo>(static_cast<anet::vision::service::IPersonRepo*>(&faceLibImpl));

    registry.Set<anet::vision::service::IFaceFeature>(static_cast<anet::vision::service::IFaceFeature*>(&faceLibImpl));
    registry.Set<anet::vision::service::IFaceImport>(static_cast<anet::vision::service::IFaceImport*>(&faceLibImpl));
    registry.Register<anet::vision::service::IBodyLibService>(
        std::make_unique<anet::vision::service::BodyLibServiceImpl>());
    registry.Register<anet::vision::service::IPersonDaoService>(
        std::make_unique<anet::vision::service::PersonDaoServiceImpl>());
    registry.Register<anet::vision::service::IArticlesReidDaoService>(
        std::make_unique<anet::vision::service::ArticlesReidDaoServiceImpl>());
    registry.Register<anet::vision::service::IPersonRecogDaoService>(
        std::make_unique<anet::vision::service::PersonRecogDaoServiceImpl>());
    registry.Register<anet::vision::service::ILiveStreamService>(
        std::make_unique<anet::vision::service::LiveStreamServiceImpl>());
    registry.Register<anet::vision::service::IOnboardingService>(
        std::make_unique<anet::vision::service::OnboardingServiceImpl>());
    registry.Register<anet::vision::service::IActionService>(std::make_unique<anet::vision::service::ActionServiceImpl>());
    registry.Register<anet::vision::service::IClientMessageService>(
        std::make_unique<anet::vision::service::ClientMessageServiceImpl>());

    registry.Register<anet::vision::service::IManagementService>(std::make_unique<anet::vision::service::ManagementService>(
        std::filesystem::path(anet::vision::path::GetCfgPath()) / "management",
        anet::vision::service::MakeNativeManagedResources()));

    auto appInfoService = std::make_unique<anet::vision::service::AppInfoServiceImpl>();
    appInfoService->SetDevId(registry.Get<anet::vision::service::IDeviceHardware>().GetDevSn());
    appInfoService->SetEngineType(anet::vision::util::kEngineType);
    registry.Register<anet::vision::service::IAppInfoService>(std::move(appInfoService));
    // Register application metadata with aliases for overview and memory diagnostics.
    auto& appInfoImpl = registry.Get<anet::vision::service::IAppInfoService>();
    registry.Set<anet::vision::service::IOverviewConfig>(
        static_cast<anet::vision::service::IOverviewConfig*>(&appInfoImpl));
    registry.Set<anet::vision::service::IMemoryDiag>(static_cast<anet::vision::service::IMemoryDiag*>(&appInfoImpl));

    registry.Register<anet::vision::service::ITimerRestartService>(
        std::make_unique<anet::vision::service::TimerRestartServiceImpl>());
}

static void InitializeServices() {
    auto& registry = anet::vision::service::ServiceRegistry::Instance();
    try {
        registry.Get<anet::vision::service::IGb28181Management>().Init();
    } catch (const std::exception&) {
        LOG_ERRO("{}", "GB28181 management unavailable; restore its configuration and key together");
    }
    try {
        registry.Get<anet::vision::service::IOnvifService>().Init();
    } catch (const std::exception&) {
        LOG_ERRO("{}", "ONVIF configuration unavailable; restore its configuration and key together");
    }

    // OSD TrueType text renderer initialization
    auto& osd                               = registry.Get<anet::vision::media::IOsdTextRenderer>();
    constexpr std::string_view kFontPaths[] = {
        "../font/SOURCEHANSANSCN-REGULAR.OTF",                             // deploy: bin/../font/
        "/data/anet-vision-deploy/font/SOURCEHANSANSCN-REGULAR.OTF",      // device deploy dir
        "/opt/anet/vision/font/SOURCEHANSANSCN-REGULAR.OTF",  // device system font
        "data/SOURCEHANSANSCN-REGULAR.OTF",                                // dev env (project root)
    };
    bool fontLoaded = false;
    for (const auto& fp : kFontPaths) {
        if (osd.Init(std::string(fp))) {
            fontLoaded = true;
            break;
        }
    }
    if (!fontLoaded) {
        LOG_WARN("{}", "OSD TrueType font not found, falling back to bmcv text rendering");
    }

    // AlgorithmService::Init() must run after ALL services are registered,
    // because it may depend on services registered later in the sequence.
    registry.Get<anet::vision::service::IAlgorithmService>().Init();

    registry.Get<anet::vision::service::INetworkConfig>().Init();

    registry.Get<anet::vision::service::IDbService>().Init();

    registry.Get<anet::vision::service::IAlarmPushService>().Init();

    registry.Get<anet::vision::service::IModelService>().Init();
    registry.Get<anet::vision::service::IDeviceInfoService>().GetCpuUtilization();
    registry.Get<anet::vision::service::ITimerRestartService>().Start();
    registry.Get<anet::vision::service::IFaceLibService>().LoadFaceData();
    registry.Get<anet::vision::service::ICameraService>().InitCameraEntities();
    registry.Get<anet::vision::service::IAppInfoService>().SetOverviewStructureRecord(true);

    registry.Get<anet::vision::service::IMqttLifecycle>().MqttStart();
}

static void InitializeExternalComponents() {
    using namespace constants;

    // Storage space periodic cleanup
    anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IStorageCleanService>().Start();

    // HTTP Server Init
    const int http_port = anet::vision::util::GetEnvIntOrDefault("ANET_VISION_HTTP_PORT", kDefaultHttpPort);
    anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IHttpLifecycle>().InitHttpServer(
        "0.0.0.0", static_cast<uint16_t>(http_port));

    // uWebSockets Server Init
    const int websocket_port = anet::vision::util::GetEnvIntOrDefault("ANET_VISION_WEBSOCKET_PORT", kDefaultWebSocketPort);
    anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IEventNotifier>().InitializeWebSocket(
        "0.0.0.0", websocket_port);

    // Device discovery multicast service (async init with retry).
    anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IDeviceDiscoveryService>().Start();

#ifndef ANET_VISION_DEV_MODE
    // Hardware watchdog — feeds /dev/watchdog to prevent system reset on hang.
    // Disabled in development builds (ANET_VISION_DEV_MODE) to avoid device resets during debugging.
    if (!anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IWatchDogService>().Start()) {
        LOG_ERRO("{}", "Hardware watchdog failed to start; watchdog protection is unavailable");
    }
#else
    LOG_WARN("{}", "Watchdog disabled (ANET_VISION_DEV_MODE build)");
#endif
}

static void StopExternalComponents() {
    auto& registry = anet::vision::service::ServiceRegistry::Instance();
    auto stop      = [](const char* name, auto&& callback) {
        try {
            callback();
        } catch (const std::exception& ex) {
            LOG_ERRO("Failed to stop {}: {}", name, ex.what());
        } catch (...) {
            LOG_ERRO("Failed to stop {}: unknown error", name);
        }
    };

    // Stop every external caller before ServiceRegistry::ShutdownAll(). Get()
    // returns non-owning references, so registry destruction is only safe after
    // ingress and background producers have joined their worker threads.
    if (registry.Has<anet::vision::service::IWatchDogService>()) {
        stop("hardware watchdog", [&registry]() {
            if (!registry.Get<anet::vision::service::IWatchDogService>().Stop()) {
                LOG_ERRO("{}", "Hardware watchdog shutdown not confirmed");
            }
        });
    }
    if (registry.Has<anet::vision::service::IHttpLifecycle>()) {
        stop("HTTP server",
             [&registry]() { registry.Get<anet::vision::service::IHttpLifecycle>().StopHttpServer(); });
    }
    if (registry.Has<anet::vision::service::IMqttLifecycle>()) {
        stop("MQTT client", [&registry]() { registry.Get<anet::vision::service::IMqttLifecycle>().MqttShutdown(); });
    }
    if (registry.Has<anet::vision::service::INetworkConfig>()) {
        stop("network configuration worker",
             [&registry]() { registry.Get<anet::vision::service::INetworkConfig>().StopAsyncApply(); });
    }
    if (registry.Has<anet::vision::service::IDeviceDiscoveryService>()) {
        stop("device discovery",
             [&registry]() { registry.Get<anet::vision::service::IDeviceDiscoveryService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::ITimerRestartService>()) {
        stop("scheduled restart timer",
             [&registry]() { registry.Get<anet::vision::service::ITimerRestartService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::ILiveStreamService>()) {
        stop("live stream workers",
             [&registry]() { registry.Get<anet::vision::service::ILiveStreamService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::ICameraService>()) {
        stop("camera background workers",
             [&registry]() { registry.Get<anet::vision::service::ICameraService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::IPicTaskLifecycle>()) {
        stop("picture task workers",
             [&registry]() { registry.Get<anet::vision::service::IPicTaskLifecycle>().TaskDeleteAll(); });
    }
    if (registry.Has<anet::vision::service::ITaskLifecycle>()) {
        stop("task workers", [&registry]() { registry.Get<anet::vision::service::ITaskLifecycle>().Shutdown(); });
    }
    if (registry.Has<anet::vision::service::ILinkageService>()) {
        stop("linkage workers", [&registry]() { registry.Get<anet::vision::service::ILinkageService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::IFaceImport>()) {
        stop("face import and feature workers",
             [&registry]() { registry.Get<anet::vision::service::IFaceImport>().Stop(); });
    }
    if (registry.Has<anet::vision::service::IAlarmPushService>()) {
        stop("alarm push workers",
             [&registry]() { registry.Get<anet::vision::service::IAlarmPushService>().Stop(); });
    }
    if (registry.Has<anet::vision::service::IEventNotifier>()) {
        stop("WebSocket server",
             [&registry]() { registry.Get<anet::vision::service::IEventNotifier>().ShutdownWebSocket(); });
    }
    if (registry.Has<anet::vision::service::IStorageCleanService>()) {
        stop("storage cleaner",
             [&registry]() { registry.Get<anet::vision::service::IStorageCleanService>().Stop(); });
    }
}

void SwDeviceInit() {
    anet::vision::util::ProcessShutdown::ResetForStartup();
    RegisterInfrastructureServices();
    RegisterBusinessServices();
    anet::vision::service::ServiceRegistry::Instance().CompleteRegistration();
    InitializeServices();
    InitializeExternalComponents();
}

void SwDeviceRun() {
    anet::vision::service::ServiceRegistry::Instance().Get<anet::vision::service::IHttpLifecycle>().RunHttpLoop();
}

void SwDeviceDestroy() {
    anet::vision::util::ProcessShutdown::Request();
    StopExternalComponents();

    // All externally driven work has stopped. It is now safe to invalidate
    // registry lookups and destroy owned services in reverse registration order.
    anet::vision::service::ServiceRegistry::Instance().ShutdownAll();
}

}  // namespace anet::vision::app
