// clang-format off
#include "service/detail/ServiceRegistry.h"
#include "service/model/impl/ModelServiceImpl.h"
// clang-format on

#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>

#include "service/model/impl/ModelConfigParser.h"
#include "service/model/impl/ModelPathMapper.h"
#include "util/ErrorCode.h"
#include "util/HandedModels.h"
#include "util/JsonFileUtil.h"
#include "util/Log.h"
#include "util/PathUtil.h"

namespace anet::vision::service {

namespace {

    anet::vision::ModelInfo HandedModelInfo(const util::HandedModel& model,
                                            const detail::ParsedModelConfig& cfg) {
        anet::vision::ModelInfo info;
        info.id      = cfg.algorithm_code;
        info.name    = cfg.model_name;
        info.version = cfg.version;
        for (const auto& parsed : cfg.labels) {
            anet::vision::ModelLabel label;
            label.code      = parsed.class_name;
            label.labelName = parsed.class_name;
            label.label     = parsed.id;
            if (parsed.thresholds.size() >= 2) {
                label.confidenceHigh = parsed.thresholds[0];
                label.confidence     = parsed.thresholds[1];
            } else if (parsed.thresholds.size() == 1) {
                label.confidenceHigh = parsed.thresholds[0];
                label.confidence     = parsed.thresholds[0];
            }
            info.labels.push_back(label);
        }
        info.bundleDigest  = model.digest;
        info.bundleVersion = model.version;
        info.bundleSigner  = model.signer;
        return info;
    }

}  // namespace

void ModelServiceImpl::Init() {
    const auto handed = util::HandedModels::Current();
    for (const auto& model : handed->All()) {
        LOG_INFO("Vision model {} from bundle {} version {} signed by {}", model.algorithm_code, model.digest,
                 model.version, model.signer);
    }
    LOG_INFO("{} vision models were handed over by the service", handed->All().size());
}

std::string ModelServiceImpl::GetModelComponentsJsonPath() {
    return anet::vision::path::GetModelComponentsJsonPath();
}

std::vector<anet::vision::Model::MsgModelComponent> ModelServiceImpl::GetModelComponents() {
    const std::string components_file_path = GetModelComponentsJsonPath();
    std::vector<anet::vision::Model::MsgModelComponent> result;

    nlohmann::json doc;
    anet::vision::util::ErrorEnum ret =
        ::anet::vision::util::JsonFileUtil::ReadJsonArray(components_file_path, doc);
    if (ret != anet::vision::util::ErrorEnum::Success) {
        LOG_WARN("Failed to read modelComponents JSON file: {}, using empty list", components_file_path);
        return result;
    }

    for (const auto& component : doc) {
        anet::vision::Model::MsgModelComponent msgComponent;
        if (component.contains("id") && component["id"].is_string())
            msgComponent.id = component["id"].get<std::string>();
        if (component.contains("componentName") && component["componentName"].is_string())
            msgComponent.componentName = component["componentName"].get<std::string>();
        if (component.contains("componentType") && component["componentType"].is_string())
            msgComponent.componentType = component["componentType"].get<std::string>();
        if (component.contains("inputParamConfig") && component["inputParamConfig"].is_string())
            msgComponent.inputParamConfig = component["inputParamConfig"].get<std::string>();
        result.push_back(msgComponent);
    }
    return result;
}

anet::vision::util::ErrorEnum ModelServiceImpl::GetModelConfig(const std::string& modelCode,
                                                               Model::MsgGetConfigSend::ResData& config) {
    const auto handed = util::HandedModels::Current();
    const auto* model = handed->Find(modelCode);
    if (model == nullptr) {
        LOG_WARN("No active vision bundle has the algorithm code {}", modelCode);
        return anet::vision::util::ErrorEnum::FileNotExist;
    }
    config.configJson        = util::ReadHandedConfig(*model);
    config.defaultConfigJson = config.configJson;
    config.isExportable      = false;
    config.bundleDigest      = model->digest;
    config.bundleVersion     = model->version;
    config.bundleSigner      = model->signer;
    return anet::vision::util::ErrorEnum::Success;
}

anet::vision::ModelInfo ModelServiceImpl::GetModelInfo(const std::string& modelCode) {
    const auto handed = util::HandedModels::Current();
    const auto* model = handed->Find(modelCode);
    if (model == nullptr) {
        return {};
    }
    const auto cfg = detail::ModelConfigParser::Parse(util::ReadHandedConfig(*model), model->digest);
    if (!cfg.valid) {
        return {};
    }
    return HandedModelInfo(*model, cfg);
}

std::vector<anet::vision::ModelInfo> ModelServiceImpl::QueryModelInfo(const std::string& modelName,
                                                                      const std::string& modelCode,
                                                                      int page_num, int page_size,
                                                                      size_t& total) {
    std::vector<anet::vision::ModelInfo> all_models;
    const auto handed = util::HandedModels::Current();
    for (const auto& model : handed->All()) {
        const auto cfg = detail::ModelConfigParser::Parse(util::ReadHandedConfig(model), model.digest);
        if (!cfg.valid)
            continue;
        auto info = HandedModelInfo(model, cfg);
        if (!modelName.empty() && info.name.find(modelName) == std::string::npos)
            continue;
        if (!modelCode.empty() && info.id.find(modelCode) == std::string::npos)
            continue;
        all_models.push_back(std::move(info));
    }

    total = all_models.size();
    if (page_num <= 0 || page_size <= 0)
        return {};
    const size_t start_idx = static_cast<size_t>(page_num - 1) * static_cast<size_t>(page_size);
    if (start_idx >= all_models.size())
        return {};
    const size_t end_idx = std::min(start_idx + static_cast<size_t>(page_size), all_models.size());
    return {all_models.begin() + static_cast<std::ptrdiff_t>(start_idx),
            all_models.begin() + static_cast<std::ptrdiff_t>(end_idx)};
}

bool ModelServiceImpl::ModelValid(const std::string& modelCode, std::string& modelName) {
    const auto info = GetModelInfo(modelCode);
    if (info.id.empty()) {
        modelName = modelCode;
        return false;
    }
    modelName = info.name;
    return true;
}

bool ModelServiceImpl::ModelValid(const std::string& modelCode) {
    std::string modelName;
    return ModelValid(modelCode, modelName);
}

bool ModelServiceImpl::GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath) {
    return ModelPathMapper::GetModelCfg(algCode, cfgPath, modelPath);
}

bool ModelServiceImpl::GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath,
                                   std::string& wordDictPath) {
    if (!ModelPathMapper::GetModelCfg(algCode, cfgPath, modelPath)) {
        return false;
    }
    // The OCR character table is named by the config and handed with the
    // model (specs/0041, VMF-5).
    std::string table;
    try {
        std::ifstream stream(cfgPath);
        const auto config = nlohmann::json::parse(stream);
        table = config.at("models").at(0).at("params").at("character_table_file").get<std::string>();
    } catch (const std::exception& error) {
        LOG_WARN("Model {} names no character table: {}", algCode, error.what());
        return false;
    }
    wordDictPath = util::HandedModels::SiblingPath(modelPath, table);
    if (wordDictPath.empty()) {
        LOG_WARN("Model {} names the character table {}, which was not handed with it", algCode, table);
        return false;
    }
    return true;
}

}  // namespace anet::vision::service
