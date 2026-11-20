add_library(anet_vision_util OBJECT
    ArchiveListingValidator.cc ArchiveListingValidator.h
    BoundedProcess.cc    BoundedProcess.h
    CipherUtil.cc        CipherUtil.h
    Egress.cc            Egress.h
    Listeners.cc         Listeners.h
    HostChanges.cc       HostChanges.h
    SecretBox.cc         SecretBox.h
    SealedMedia.cc       SealedMedia.h
    DateTimeFormat.cc    DateTimeFormat.h
    DurationLogger.cc    DurationLogger.h
    DurationStat.cc      DurationStat.h
    ErrorCode.cc         ErrorCode.h
    Exception.cc         Exception.h
    Exec.cc              Exec.h
    FeatureComparison.cc FeatureComparison.h
    FileUtil.cc          FileUtil.h
    FpsCalc.cc           FpsCalc.h
    FpsCtrl.cc           FpsCtrl.h
    HandedModels.cc      HandedModels.h
    GeometricPos.cc      GeometricPos.h
    HttpUrlUtil.cc       HttpUrlUtil.h
    JsonFileUtil.cc      JsonFileUtil.h
    LiveFlvHub.cc        LiveFlvHub.h
    Log.cc               Log.h
    NToL.cc              NToL.h
    PeriodicTimer.cc     PeriodicTimer.h
    ResourceBudget.cc    ResourceBudget.h
    RtspUrlUtil.cc       RtspUrlUtil.h
    ScoreCalc.cc         ScoreCalc.h
    StringUtil.cc        StringUtil.h
    Thread.cc            Thread.h
    ThreadRegistry.cc    ThreadRegistry.h
    TimeUtil.cc          TimeUtil.h
    Transcode.cc         Transcode.h
    UuidUtil.cc          UuidUtil.h
    PathUtil.cc          PathUtil.h
    VehicleDict.cc       VehicleDict.h
    Version.cc           Version.h
    # Header-only modules
    AiTypes.h
    AsyncQueue.h
    FormatString.h
    GeometricCalculation.h
    InferConstants.h
    JsonStructUtil.h
    Keys.h
    LimitedType.h
    LogicCalc.h
    MsgBaseTypes.h
    MsgDynamicElement.h
    PaginationHelper.h
    SafeParse.h
    TimingConstants.h
    VideoInfo.h
    Point.h
    Rect.h

    MsgBaseTypes.cc
    MsgDynamicElement.cc
    LogicCalc.cc
    dto/FilterTypes.cc
    dto/ServerMsgTypes.cc
    dto/EventMsgTypes.cc
    dto/ClientMsgEvent.cc
    dto/CameraMsgTypes.cc
    dto/TaskMsgTypes.cc
    dto/TaskMsgTypes_TaskCreate.cc
    dto/TaskMsgTypes_PicTask.cc
    dto/PictureWorkflow.cc
    dto/OverviewTypes.cc
    dto/AlgorithmPacketDto.cc
    dto/AlgorithmMsgTypes.cc
)

# Project headers
target_include_directories(anet_vision_util PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${ANET_VISION_RUNTIME_PATHS_INCLUDE_DIR}
)

target_link_libraries(anet_vision_util PRIVATE anet_vision_common cryptopp uuid)
