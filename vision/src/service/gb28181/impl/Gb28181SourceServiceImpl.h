#pragma once

#include <string>

#include "service/gb28181/IGb28181SourceService.h"

namespace anet::vision::service {

class Gb28181SourceServiceImpl final : public IGb28181SourceService {
public:
    bool Resolve(const std::string& source, Gb28181Source& resolved) const override;
    bool IsStreamActive(const std::string& source) override;
};

}  // namespace anet::vision::service
