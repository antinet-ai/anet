#pragma once

#include <string>

#include "platform/SystemReboot.h"
#include "service/system/ISystemOperationService.h"

namespace anet::vision::service {

class SystemOperationServiceImpl : public ISystemOperationService {
public:
    SystemOperationServiceImpl()           = default;
    ~SystemOperationServiceImpl() override = default;

    // ---- ISystemOperationService ----
    void RebootDevice(const std::string& reason) override;
    void ResetDevice(const std::string& reason) override;
    anet::vision::util::ErrorEnum ExportLogs(std::string& fileName, std::string& fileUrl) override;
    anet::vision::util::ErrorEnum Upgrade(const std::string& filePath) override;
    anet::vision::util::ErrorEnum CheckUpgradeSpace(std::uint64_t packageSizeBytes, bool cleanupEventMedia,
                                             UpgradeSpaceStatus& status) override;
    void ShowThreadDebugInfo() override;

private:
    anet::vision::platform::RebootManager reboot_mgr_;
};

}  // namespace anet::vision::service
