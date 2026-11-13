#pragma once

#include <string>

#include "service/modelguard/IModelAuthorizationService.h"

namespace anet::vision::service {

class ModelAuthorizationServiceImpl final : public IModelAuthorizationService {
public:
    explicit ModelAuthorizationServiceImpl(
        std::string provision_tool = "/opt/anet/vision/bin/anet-vision-model-provision");

    ModelAuthorizationStatus Status() override;
    util::ErrorEnum CreateDeviceRequest(std::string& file_path, std::string& file_name) override;
    util::ErrorEnum InstallCertificate(const std::string& file_path) override;

private:
    bool ToolAvailable() const;
    std::string provision_tool_;
};

}  // namespace anet::vision::service
