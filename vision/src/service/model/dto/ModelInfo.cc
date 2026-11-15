// Model metadata JSON serialization.

#include "service/model/dto/ModelInfo.h"

#include <nlohmann/json.hpp>

// Auto-generated JSON serialization
namespace anet::vision {
void from_json(const nlohmann::json& j, ModelLabel& v) {
    if (j.contains("code") && !j["code"].is_null())
        j.at("code").get_to(v.code);
    if (j.contains("confidenceHigh") && !j["confidenceHigh"].is_null())
        j.at("confidenceHigh").get_to(v.confidenceHigh);
    if (j.contains("confidence") && !j["confidence"].is_null())
        j.at("confidence").get_to(v.confidence);
}

void to_json(nlohmann::json& j, const ModelLabel& v) {
    j["code"]           = v.code;
    j["confidenceHigh"] = v.confidenceHigh;
    j["confidence"]     = v.confidence;
}

void from_json(const nlohmann::json& j, ModelInfo& v) {
    if (j.contains("id") && !j["id"].is_null())
        j.at("id").get_to(v.id);
    if (j.contains("name") && !j["name"].is_null())
        j.at("name").get_to(v.name);
    if (j.contains("version") && !j["version"].is_null())
        j.at("version").get_to(v.version);
    if (j.contains("timestamp") && !j["timestamp"].is_null())
        j.at("timestamp").get_to(v.timestamp);
    if (j.contains("labels") && !j["labels"].is_null())
        j.at("labels").get_to(v.labels);
    if (j.contains("bundleDigest") && !j["bundleDigest"].is_null())
        j.at("bundleDigest").get_to(v.bundleDigest);
    if (j.contains("bundleVersion") && !j["bundleVersion"].is_null())
        j.at("bundleVersion").get_to(v.bundleVersion);
    if (j.contains("bundleSigner") && !j["bundleSigner"].is_null())
        j.at("bundleSigner").get_to(v.bundleSigner);
}

void to_json(nlohmann::json& j, const ModelInfo& v) {
    j["id"]            = v.id;
    j["name"]          = v.name;
    j["version"]       = v.version;
    j["timestamp"]     = v.timestamp;
    j["labels"]        = v.labels;
    j["bundleDigest"]  = v.bundleDigest;
    j["bundleVersion"] = v.bundleVersion;
    j["bundleSigner"]  = v.bundleSigner;
}

}  // namespace anet::vision
