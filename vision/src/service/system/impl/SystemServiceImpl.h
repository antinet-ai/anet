#pragma once

#include <memory>
#include <shared_mutex>
#include <string>

#include "service/system/IConfigNetworkService.h"
#include "service/system/IConfigReadService.h"
#include "service/system/IConfigWriteService.h"

namespace anet::vision::service {

// Serialization envelope for alarmParam.json; defined in SystemServiceImpl.cc.
struct CfgAlarmParamInfo;

class SystemServiceImpl : public IConfigReadService,
                          public IConfigWriteService,
                          public IConfigNetworkService {
public:
    SystemServiceImpl();
    ~SystemServiceImpl() override;

    // ---- IConfigReadService ----
    anet::vision::CfgAlarmParamOverviewInfo GetPictureQuality() override;
    anet::vision::CfgAlarmParamVideoRecordInfo GetAlarmVideoDuration() override;
    anet::vision::CfgRebootParamInfo GetRebootParam() override;
    SystemLogoInfo GetSystemLogo() override;
    bool GetDebugMode() override;
    std::vector<std::string> GetShieldedActions() override;
    bool GetActionSwitch(const std::string& actionId) override;
    void GetPopUpParam(int& popUpSwitch, int& audioPlay, int& popUpDuration) override;
    anet::vision::RunMode GetRunMode() override;
    bool GetResourceLimit() override;
    bool IsNetworkModel() override;

    // ---- IConfigWriteService ----
    anet::vision::util::ErrorEnum SetPictureQuality(anet::vision::CfgAlarmParamOverviewInfo info) override;
    anet::vision::util::ErrorEnum ResetPictureQuality() override;
    anet::vision::util::ErrorEnum SetAlarmVideoDuration(anet::vision::CfgAlarmParamVideoRecordInfo info) override;
    anet::vision::util::ErrorEnum ResetAlarmVideoDuration() override;
    anet::vision::util::ErrorEnum SetRebootParam(anet::vision::CfgRebootParamInfo info) override;
    anet::vision::util::ErrorEnum ResetRebootParam() override;
    anet::vision::util::ErrorEnum SetSystemLogo(const std::string& systemName, const std::string& logoFileType,
                                         const std::vector<uint8_t>& logoImg,
                                         const std::string& bigScreenName) override;
    void SetDebugMode(bool enable) override;
    anet::vision::util::ErrorEnum SetShieldedActions(const std::vector<std::string>& actions) override;
    anet::vision::util::ErrorEnum SetPopUpParam(int popUpSwitch, int audioPlay, int popUpDuration) override;
    anet::vision::util::ErrorEnum SetRunMode(anet::vision::RunMode mode) override;
    anet::vision::util::ErrorEnum SetResourceLimit(bool enable) override;

    // ---- IConfigNetworkService ----
    HttpPushParam GetHttpInterfaceParam() override;
    anet::vision::util::ErrorEnum SetHttpInterfaceParam(const HttpPushParam& param) override;
    MqttParam GetMqttParam() override;
    anet::vision::util::ErrorEnum SetMqttParam(const MqttParam& param) override;
    IotNetworkParam GetIotNetworkParam() override;
    anet::vision::util::ErrorEnum SetIotNetworkParam(const std::string& httpUrl, const std::string& mqttIp,
                                              int mqttPort) override;

private:
    // Alarm config state (migrated from CfgAlarmParam singleton)
    mutable std::shared_mutex alarm_mtx_;
    std::string alarm_cfg_file_{"alarmParam.json"};
    anet::vision::CfgAlarmParamOverviewInfo overview_config_;
    anet::vision::CfgAlarmParamVideoRecordInfo video_record_config_;

    bool SaveAlarmCfg(const CfgAlarmParamInfo& cfg);

    // Reboot config state (migrated from CfgRebootParam singleton)
    mutable std::shared_mutex reboot_mtx_;
    std::string reboot_cfg_file_{"devRebootParam.json"};
    anet::vision::CfgRebootParamInfo reboot_config_;

    bool SaveRebootCfg(const anet::vision::CfgRebootParamInfo& cfg);

    // System config state (migrated from CfgSystemParam singleton)
    struct SysConfigState;
    std::unique_ptr<SysConfigState> sys_config_state_;
};

}  // namespace anet::vision::service
