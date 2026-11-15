/// @file IModelService.h
/// @brief The models this worker may use: only those the service handed over as
///        signed bundles (specs/0032). Nothing here changes a model.
#pragma once

#include <string>
#include <vector>

#include "service/model/IModelPathMapping.h"
#include "service/model/IModelQuery.h"
#include "service/model/dto/ModelDto.h"
#include "util/ErrorCode.h"

namespace anet::vision::service {

class IModelService : public IModelQuery, public IModelPathMapping {
public:
    virtual ~IModelService() = default;

    virtual void Init() = 0;

    virtual std::string GetModelComponentsJsonPath() = 0;

    /// A handed model's signed config.json, with its bundle's digest, version
    /// and signer.
    virtual anet::vision::util::ErrorEnum GetModelConfig(const std::string& modelCode,
                                                         Model::MsgGetConfigSend::ResData& config) = 0;
};

}  // namespace anet::vision::service
