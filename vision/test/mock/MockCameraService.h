#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/camera/ICameraService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockCameraService : public anet::vision::service::ICameraService {
public:
    MAKE_MOCK0(Stop, void(), override);
    MAKE_MOCK2(Add, anet::vision::util::ErrorEnum(anet::vision::MsgCameraInfo&, std::string&), override);
    MAKE_MOCK1(Update, anet::vision::util::ErrorEnum(anet::vision::MsgCameraInfo&), override);
    MAKE_MOCK1(Delete, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK5(Query, std::vector<anet::vision::MsgCameraInfo>(const std::string&, int, int, int, size_t&),
               override);
    MAKE_MOCK3(ModifyTaskParam,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, anet::vision::MsgTaskConfig&),
               override);
    MAKE_MOCK4(SaveOrUpdateTask,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const anet::vision::MsgTaskConfig&,
                                      const std::string&),
               override);
    MAKE_MOCK3(QueryTaskParam,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&,
                                      std::vector<anet::vision::MsgDynamicKeyValue>&),
               override);
    MAKE_MOCK4(ModifyTaskArea,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&,
                                      const std::vector<anet::vision::MsgTaskArea>&,
                                      const std::vector<anet::vision::MsgTaskArea>&),
               override);
    MAKE_MOCK4(QueryTaskArea,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&,
                                      std::vector<anet::vision::MsgTaskArea>&, std::vector<anet::vision::MsgTaskArea>&),
               override);
    MAKE_MOCK3(ModifyTaskStrategy,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::string&), override);
    MAKE_MOCK3(QueryTaskStrategy,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, std::string&), override);
    MAKE_MOCK3(SwitchTask, anet::vision::util::ErrorEnum(const std::string&, const std::string&, bool), override);
    MAKE_MOCK3(QuerySwitch, anet::vision::util::ErrorEnum(const std::string&, const std::string&, bool&), override);
    MAKE_MOCK2(DeleteTask, anet::vision::util::ErrorEnum(const std::string&, const std::string&), override);
    MAKE_MOCK1(GetTasks, std::vector<service::camera::CameraTaskDto>(const std::string&), override);
    MAKE_MOCK2(NotifyAlgorithmsChanged, void(const std::vector<std::string>&, bool), override);
    MAKE_MOCK1(NotifyAlgorithmsDeleted, void(const std::vector<std::string>&), override);
    MAKE_MOCK1(IsAlgorithmInUse, bool(const std::string&), const override);
    MAKE_MOCK1(ScheduleInUse, bool(const std::string&), override);
    MAKE_MOCK1(AcquirePreviewChannel, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK1(ReleasePreviewChannel, void(const std::string&), override);
    MAKE_MOCK2(CaptureImage, VideoFramePtr(const std::string&, int), override);
    MAKE_MOCK4(BindTaskLibPara,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::vector<std::string>&,
                                      const std::string&),
               override);
    MAKE_MOCK0(IsIotNetworkMode, bool(), override);
    MAKE_MOCK1(EncodeJpeg, std::vector<uint8_t>(const VideoFramePtr&), override);
    MAKE_MOCK1(GetWebLocalPath, std::string(int64_t), override);
    MAKE_MOCK1(GetWebAccessPath, std::string(int64_t), override);
    MAKE_MOCK0(QueryUsbCameraList, std::vector<anet::vision::camera::MsgUsbCameraDevice>(), override);
    MAKE_MOCK1(GetChannelInst, anet::vision::AlgChannelPtr(const std::string&), override);
    MAKE_MOCK1(GetChannelName, std::string(const std::string&), const override);
    MAKE_MOCK0(InitCameraEntities, void(), override);
};

}  // namespace anet::vision::test
