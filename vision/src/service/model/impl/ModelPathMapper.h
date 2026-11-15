#pragma once

#include <string>

namespace anet::vision::service {

/// Resolves algorithm codes through the handed models only (specs/0032,
/// VMT-10): never a directory, never a path built from another.
class ModelPathMapper {
public:
    static bool GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath);
};

}  // namespace anet::vision::service
