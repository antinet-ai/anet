/// @file IModelPathMapping.h
/// @brief Resolves an algorithm code to the configuration and model file of
///        the model the service handed over for it (specs/0032, VMT-10).
#pragma once

#include <string>

namespace anet::vision::service {

class IModelPathMapping {
public:
    virtual ~IModelPathMapping() = default;

    /// The `/proc/self/fd` paths of a handed model's config.json and model file.
    /// @return false when no handed model has this code.
    virtual bool GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath) = 0;

    /// For models that also need a word dictionary, which a handed model never
    /// carries: always false until multi-file models have their spec.
    virtual bool GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath,
                             std::string& wordDictPath) = 0;
};

}  // namespace anet::vision::service
