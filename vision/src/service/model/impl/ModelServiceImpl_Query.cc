// clang-format off
#include "service/model/impl/ModelServiceImpl.h"
// clang-format on

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "service/model/impl/ModelConfigParser.h"
#include "util/HandedModels.h"
#include "util/JsonStructUtil.h"
#include "util/Log.h"
#include "util/NnBackendConstants.h"

namespace anet::vision::service {

void ModelServiceImpl::QueryModels(const std::string& modelName, const std::string& modelCode, int page_num,
                                   int page_size, int& total,
                                   std::vector<anet::vision::Model::MsgModel>& rows) {
    std::vector<anet::vision::Model::MsgModel> all_models;
    const auto handed = util::HandedModels::Current();
    for (const auto& handed_model : handed->All()) {
        const auto cfg =
            detail::ModelConfigParser::Parse(util::ReadHandedConfig(handed_model), handed_model.digest);
        if (!cfg.valid)
            continue;

        anet::vision::Model::MsgModel model;
        model.modelCode     = cfg.algorithm_code;
        model.id            = cfg.algorithm_code;
        model.modelName     = cfg.model_name;
        model.inputCount    = cfg.input.count;
        model.inputDim      = cfg.input.dim;
        model.outputCount   = cfg.output.count;
        model.outputDim     = cfg.output.dim;
        model.version       = cfg.version;
        model.gpuCode       = cfg.chip_type.empty() ? anet::vision::util::kEngineType : cfg.chip_type;
        model.isExportable  = false;
        model.bundleDigest  = handed_model.digest;
        model.bundleVersion = handed_model.version;
        model.bundleSigner  = handed_model.signer;

        std::vector<anet::vision::Model::MsgModelLabel> model_labels;
        for (const auto& pl : cfg.labels) {
            anet::vision::Model::MsgModelLabel label;
            label.label      = pl.id;
            label.class_name = pl.class_name;
            label.threshold  = pl.thresholds;
            label.nameCn     = pl.class_name;
            model_labels.push_back(std::move(label));
        }
        if (!model_labels.empty() && !anet::vision::util::EncodeJson(model_labels, model.label)) {
            throw std::runtime_error("the labels of bundle " + handed_model.digest + " could not be encoded");
        }

        if (!modelName.empty() && model.modelName.find(modelName) == std::string::npos)
            continue;
        if (!modelCode.empty() && model.modelCode != modelCode)
            continue;
        all_models.push_back(std::move(model));
    }

    std::sort(all_models.begin(), all_models.end(),
              [](const anet::vision::Model::MsgModel& a, const anet::vision::Model::MsgModel& b) {
                  return a.modelCode < b.modelCode;
              });

    total           = static_cast<int>(all_models.size());
    int p_num       = page_num > 0 ? page_num : 1;
    int p_sz        = page_size > 0 ? page_size : 10;
    int start_index = (p_num - 1) * p_sz;
    int end_index   = start_index + p_sz;
    if (start_index < static_cast<int>(all_models.size())) {
        if (end_index > static_cast<int>(all_models.size()))
            end_index = static_cast<int>(all_models.size());
        for (int i = start_index; i < end_index; i++)
            rows.push_back(all_models[i]);
    }
}

std::vector<anet::vision::Model::MsgAtomicModel> ModelServiceImpl::QueryAtomicModels(
    const std::string& modelName, const std::string& modelType, const std::string& filePath) {
    if (!filePath.empty()) {
        throw std::invalid_argument("a model list names no directory; models come only from signed bundles");
    }
    std::vector<anet::vision::Model::MsgAtomicModel> result;
    const auto handed = util::HandedModels::Current();
    for (const auto& handed_model : handed->All()) {
        const auto cfg =
            detail::ModelConfigParser::Parse(util::ReadHandedConfig(handed_model), handed_model.digest);
        if (!cfg.valid)
            continue;

        anet::vision::Model::MsgAtomicModel model;
        model.atomicCode    = cfg.algorithm_code;
        model.atomicName    = cfg.model_name;
        model.bundleDigest  = handed_model.digest;
        model.bundleVersion = handed_model.version;
        model.bundleSigner  = handed_model.signer;
        // Filter by modelName
        if (!modelName.empty() && model.atomicName.find(modelName) == std::string::npos) {
            LOG_DEBUG("Model name filter mismatch: '{}' (expected: '{}')", model.atomicName, modelName);
            continue;
        }

        // Filter by modelType (category matching)
        if (!modelType.empty()) {
            std::string mt_lower = cfg.model_type, dtLower = modelType;
            std::transform(mt_lower.begin(), mt_lower.end(), mt_lower.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            std::transform(dtLower.begin(), dtLower.end(), dtLower.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            bool type_match = false;
            if (dtLower == "detector")
                type_match = (mt_lower.find("_det") != std::string::npos || mt_lower == "detector");
            else if (dtLower == "classify")
                type_match = (mt_lower.find("classify") != std::string::npos || mt_lower == "classify");
            else
                type_match = (mt_lower == dtLower);
            if (!type_match) {
                LOG_DEBUG("Model type filter mismatch: '{}' (expected: '{}')", cfg.model_type, modelType);
                continue;
            }
        }

        // Convert parsed labels to MsgAtomicModelLabel
        for (const auto& pl : cfg.labels) {
            anet::vision::Model::MsgAtomicModelLabel label;
            label.label      = pl.id;
            label.class_name = pl.class_name;
            label.threshold  = pl.thresholds.empty() ? 0.0f : pl.thresholds[0];
            label.used       = false;
            label.nameCN     = pl.class_name;
            model.labelList.push_back(std::move(label));
        }

        // Serialize labelList to JSON string for frontend
        if (!model.labelList.empty()) {
            nlohmann::json labelArray = nlohmann::json::array();

            for (const auto& label : model.labelList) {
                nlohmann::json labelObj = {{"label", label.label},
                                           {"class_name", label.class_name},
                                           {"nameCN", label.nameCN},
                                           {"threshold", {label.threshold}},
                                           {"used", label.used}};
                labelArray.push_back(std::move(labelObj));
            }

            model.label = labelArray.dump();

            LOG_DEBUG("Generated label JSON for model {}: {} labels", model.atomicCode,
                      model.labelList.size());
        } else {
            LOG_WARN("Model {} has no labels", model.atomicCode);
        }

        if (!model.atomicCode.empty() && !model.atomicName.empty()) {
            result.push_back(std::move(model));
        } else {
            LOG_WARN("Bundle {} names no algorithm code or model name", handed_model.digest);
        }
    }
    return result;
}

}  // namespace anet::vision::service
