/*!
 * Copyright (c) 2023 by Contributors
 * \file config.cc
 * \brief Configuration handling logic for Predictor
 */
#include <string>

#include <anet_trees/predictor.h>
#include <anet_trees/logging.h>

#include <rapidjson/document.h>

namespace anet_trees::predictor {

Configuration::Configuration(std::string const& config_json) {
  rapidjson::Document parsed_config;
  parsed_config.Parse(config_json);

  if (parsed_config.IsObject()) {
    auto itr = parsed_config.FindMember("predict_type");
    if (itr != parsed_config.MemberEnd() && itr->value.IsString()) {
      auto value = std::string(itr->value.GetString());
      if (value == "default") {
        this->pred_kind = PredictKind::kPredictDefault;
      } else if (value == "raw") {
        this->pred_kind = PredictKind::kPredictRaw;
      } else if (value == "leaf_id") {
        this->pred_kind = PredictKind::kPredictLeafID;
      } else if (value == "score_per_tree") {
        this->pred_kind = PredictKind::kPredictPerTree;
      } else {
        ANET_TREES_LOG(FATAL) << "Unknown prediction type: " << value;
      }
    } else {
      ANET_TREES_LOG(FATAL) << "The field \"predict_type\" must be specified";
    }
    itr = parsed_config.FindMember("nthread");
    if (itr != parsed_config.MemberEnd()) {
      ANET_TREES_CHECK(itr->value.IsInt()) << "nthread must be an integer";
      this->nthread = itr->value.GetInt();
    }
  } else {
    ANET_TREES_LOG(FATAL) << "The JSON string must be a valid JSON object";
  }
}

}  // namespace anet_trees::predictor
