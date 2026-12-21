/// \file all_models.hpp
/// \brief all_models class
/// \author AnetNpuLm Team
/// \date 2025-09-10
/// \version 0.9.24
/// \note This is a header file for the all_models class
#pragma once

#include "AutoModel/automodel.hpp"
#include "AutoModel/model_frontend.hpp"
#include "model_list.hpp"
#include "utils/utils.hpp"

struct ModelLoadPlan {
    std::string tag;
    std::string family;
    nlohmann::json info;
    anet_npu_lm::backend::BackendSelection selection;

    anet_npu_lm_rt::device* prepare_device(anet_npu_lm_rt::device* shared, const std::string& power_mode) const {
        const auto traits = anet_npu_lm::backend::BackendRegistry::instance().traits(family, selection.backend, selection.provider);
        return prepare_backend_device(traits, [&] { return utils::require_npu_device(shared, power_mode); });
    }
};

inline ModelLoadPlan resolve_model_load(const std::string& model_tag, model_list& available_models,
                                        const std::string& requested_backend) {
    if (!available_models.is_model_supported(available_models.rectify_model_tag(model_tag))) {
        throw std::invalid_argument("Model tag '" + model_tag + "' is not supported.");
    }

    auto [new_model_tag, model_info] = available_models.get_model_info(model_tag);
    std::string family = model_info.at("details").at("family").get<std::string>();

    auto& registry = anet_npu_lm::frontend::FrontendRegistry::instance();
    if (!registry.has(family)) {
        throw std::runtime_error("No frontend for model family '" + family + "'");
    }
    auto selection = anet_npu_lm::backend::resolve_model_backend(model_info, requested_backend);
    return {std::move(new_model_tag), std::move(family), std::move(model_info), std::move(selection)};
}

inline std::pair<std::string, anet_npu_lm::frontend::FrontendPtr> get_auto_model(
    const std::string& model_tag, model_list& available_models,
    anet_npu_lm_rt::device* npu_device_inst, const std::string& requested_backend = "",
    const std::string& power_mode = "performance") {
    auto plan = resolve_model_load(model_tag, available_models, requested_backend);
    auto* device = plan.prepare_device(npu_device_inst, power_mode);
    return {plan.tag, anet_npu_lm::frontend::FrontendRegistry::instance().create(plan.family, device)};
}
