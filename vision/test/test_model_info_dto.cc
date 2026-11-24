#include <nlohmann/json.hpp>
#include <string>

#include "catch_amalgamated.hpp"
#include "service/model/IModelQuery.h"

TEST_CASE("Model query exposes complete metadata and stable JSON", "[model-dto]") {
    anet::vision::ModelInfo model;
    REQUIRE(model.timestamp == 0);
    anet::vision::ModelLabel label;
    REQUIRE(label.confidenceHigh == -1.0f);
    REQUIRE(label.confidence == -1.0f);
    const nlohmann::json empty = model;
    REQUIRE(
        empty ==
        nlohmann::json::parse(
            R"({"id":"","name":"","version":"","timestamp":0,"labels":[],"bundleDigest":"","bundleVersion":0,"bundleSigner":""})"));

    model.id             = "m1";
    model.name           = "é€\"model\\\n";
    model.version        = "v2";
    model.timestamp      = 5000000000LL;
    model.bundleDigest   = std::string(64, 'a');
    model.bundleVersion  = 3;
    model.bundleSigner   = "vendor";
    label.code           = "person";
    label.labelName      = "not serialized";
    label.label          = "also not serialized";
    label.confidenceHigh = 0.75f;
    label.confidence     = 0.5f;
    model.labels.push_back(label);
    const nlohmann::json expected = {
        {"id", "m1"},
        {"name", "é€\"model\\\n"},
        {"version", "v2"},
        {"timestamp", 5000000000LL},
        {"labels", {{{"code", "person"}, {"confidenceHigh", 0.75}, {"confidence", 0.5}}}},
        {"bundleDigest", std::string(64, 'a')},
        {"bundleVersion", 3},
        {"bundleSigner", "vendor"}};
    const nlohmann::json encoded = model;
    REQUIRE(encoded == expected);
    const auto decoded = nlohmann::json::parse(encoded.dump(-1, ' ', true)).get<anet::vision::ModelInfo>();
    REQUIRE(decoded.name == model.name);
    REQUIRE(decoded.timestamp == model.timestamp);
    REQUIRE(decoded.bundleDigest == model.bundleDigest);
    REQUIRE(decoded.bundleVersion == 3);
    REQUIRE(decoded.bundleSigner == "vendor");
    REQUIRE(decoded.labels.at(0).labelName.empty());
    REQUIRE(decoded.labels.at(0).label.empty());
}

TEST_CASE("Model metadata keeps absent and null fields and rejects wrong types", "[model-dto]") {
    anet::vision::ModelLabel label{"code", "name", "label", 0.75f, 0.5f};
    anet::vision::ModelInfo model{"id", "name", "version", 42, "digest", 3, "signer", {label}};
    nlohmann::json::object().get_to(model);
    nlohmann::json::parse(
        R"({"id":null,"name":null,"version":null,"timestamp":null,"labels":null,"bundleDigest":null,"path":"ignored"})")
        .get_to(model);
    REQUIRE(model.id == "id");
    REQUIRE(model.name == "name");
    REQUIRE(model.version == "version");
    REQUIRE(model.timestamp == 42);
    REQUIRE(model.bundleDigest == "digest");
    REQUIRE(model.bundleVersion == 3);
    REQUIRE(model.labels.size() == 1);
    nlohmann::json::object().get_to(label);
    nlohmann::json::parse(
        R"({"code":null,"confidenceHigh":null,"confidence":null,"labelName":"ignored","label":"ignored"})")
        .get_to(label);
    REQUIRE(label.code == "code");
    REQUIRE(label.labelName == "name");
    REQUIRE(label.label == "label");
    REQUIRE(label.confidenceHigh == 0.75f);
    REQUIRE(label.confidence == 0.5f);
    REQUIRE_THROWS_AS(nlohmann::json({{"timestamp", "wrong"}}).get_to(model), nlohmann::json::type_error);
    REQUIRE_THROWS_AS(nlohmann::json({{"confidence", "wrong"}}).get_to(label), nlohmann::json::type_error);
    nlohmann::json({{"labels", nlohmann::json::array()}}).get_to(model);
    REQUIRE(model.labels.empty());
}
