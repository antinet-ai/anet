// The models this worker may use: the handed set only (specs/0032).
#pragma once

#include <string>
#include <vector>

#include "service/model/IModelService.h"

namespace anet::vision::util {
struct HandedModel;
}

namespace anet::vision::service {

class ModelServiceImpl : public IModelService {
public:
    ModelServiceImpl() = default;

    void Init() override;

    std::string GetModelComponentsJsonPath() override;

    bool ModelValid(const std::string& modelCode) override;
    bool ModelValid(const std::string& modelCode, std::string& modelName) override;
    std::vector<anet::vision::ModelInfo> QueryModelInfo(const std::string& modelName,
                                                        const std::string& modelCode, int pageNum,
                                                        int pageSize, size_t& total) override;
    anet::vision::ModelInfo GetModelInfo(const std::string& modelCode) override;

    anet::vision::util::ErrorEnum GetModelConfig(const std::string& modelCode,
                                                 Model::MsgGetConfigSend::ResData& config) override;

    std::vector<anet::vision::Model::MsgModelComponent> GetModelComponents() override;

    void QueryModels(const std::string& modelName, const std::string& modelCode, int pageNum, int pageSize,
                     int& total, std::vector<anet::vision::Model::MsgModel>& rows) override;
    std::vector<anet::vision::Model::MsgAtomicModel> QueryAtomicModels(const std::string& modelName,
                                                                       const std::string& modelType,
                                                                       const std::string& filePath) override;

    bool GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath) override;
    bool GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath,
                     std::string& wordDictPath) override;
};

}  // namespace anet::vision::service
