#include <sys/stat.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>

#include "catch_amalgamated.hpp"
#include "service/model/impl/ModelServiceImpl.h"
#include "support/HandedModelFixture.h"
#include "support/ScopedPathOverride.h"
#include "util/HandedModels.h"
#include "util/PathUtil.h"

using namespace anet::vision::service;
using namespace anet::vision;

namespace {

/// Installs a handed set for one test and puts an empty one back after it.
struct ScopedHandedModels {
    explicit ScopedHandedModels(std::vector<util::HandedModel> models) {
        util::HandedModels::Install(std::make_shared<const util::HandedModels>(std::move(models)));
    }
    ~ScopedHandedModels() {
        util::HandedModels::Install(
            std::make_shared<const util::HandedModels>(std::vector<util::HandedModel>{}));
    }
    ScopedHandedModels(const ScopedHandedModels&)            = delete;
    ScopedHandedModels& operator=(const ScopedHandedModels&) = delete;
};

void PlantModelDirectory(const std::filesystem::path& models, const std::string& code) {
    const auto directory = models / ("prod_PLANTED_" + code + "_planted_V1.0.0");
    std::filesystem::create_directories(directory);
    std::ofstream(directory / "config.json") << test::HandedConfig(code);
    std::ofstream(directory / (std::string("model") + util::kModelFileExt)) << "planted weights";
}

}  // namespace

TEST_CASE("ModelServiceImpl: only the handed models exist", "[model-service][handed-models]") {
    const std::string root = "/tmp/anet_vision_test_" +
                             std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    anet::vision::test::ScopedPathOverride path_override(root + "/udata", root + "/adata");

    std::vector<util::HandedModel> models;
    models.push_back(test::MakeHandedModel("9275710", test::HandedConfig("9275710")));
    models.push_back(test::MakeHandedModel("7982161", test::HandedConfig("7982161")));
    for (auto& model : models) {
        REQUIRE(util::CheckHandedModel(model).empty());
    }
    ScopedHandedModels handed(std::move(models));

    PlantModelDirectory(std::filesystem::path(root) / "udata" / "resource" / "models", "1111111");
    PlantModelDirectory(std::filesystem::path(anet::vision::path::GetResourcePath()) / "models", "2222222");

    ModelServiceImpl service;
    service.Init();

    SECTION("The catalogue lists the handed models with their bundles and nothing planted") {
        int total = 0;
        std::vector<Model::MsgModel> rows;
        service.QueryModels("", "", 1, 10, total, rows);
        REQUIRE(total == 2);
        REQUIRE(rows.size() == 2);
        CHECK(rows[0].modelCode == "7982161");
        CHECK(rows[1].modelCode == "9275710");
        for (const auto& row : rows) {
            CHECK(row.bundleDigest.size() == 64);
            CHECK(row.bundleVersion == 3);
            CHECK(row.bundleSigner == "vendor");
            CHECK_FALSE(row.isExportable);
        }
        const auto atomic = service.QueryAtomicModels("", "", "");
        REQUIRE(atomic.size() == 2);
        CHECK(atomic[0].bundleSigner == "vendor");
        size_t info_total = 0;
        CHECK(service.QueryModelInfo("", "", 1, 10, info_total).size() == 2);
        CHECK(info_total == 2);
        CHECK_FALSE(service.ModelValid("1111111"));
        CHECK_FALSE(service.ModelValid("2222222"));
        CHECK(service.ModelValid("9275710"));
    }

    SECTION("A model resolves to the descriptors it was handed, never to a directory") {
        std::string config;
        std::string model;
        REQUIRE(service.GetModelCfg("9275710", config, model));
        CHECK(config.rfind("/proc/self/fd/", 0) == 0);
        CHECK(model.rfind("/proc/self/fd/", 0) == 0);
        struct stat status {};
        REQUIRE(stat(model.c_str(), &status) == 0);
        CHECK(S_ISREG(status.st_mode));
        CHECK_FALSE(service.GetModelCfg("1111111", config, model));
        CHECK_FALSE(service.GetModelCfg("2222222", config, model));
        std::string words;
        CHECK_FALSE(service.GetModelCfg("9275710", config, model, words));
    }

    SECTION("The configuration read back is the signed one, with its bundle") {
        Model::MsgGetConfigSend::ResData config;
        REQUIRE(service.GetModelConfig("7982161", config) == util::ErrorEnum::Success);
        CHECK(config.configJson == test::HandedConfig("7982161"));
        CHECK(config.defaultConfigJson == config.configJson);
        CHECK_FALSE(config.isExportable);
        CHECK(config.bundleVersion == 3);
        CHECK(service.GetModelConfig("1111111", config) == util::ErrorEnum::FileNotExist);
    }

    SECTION("A list naming a directory is refused") {
        CHECK_THROWS(service.QueryAtomicModels("", "", root + "/udata/resource/models"));
    }

    std::error_code error;
    std::filesystem::remove_all(root, error);
}

TEST_CASE("CheckHandedModel refuses what this build cannot use", "[handed-models]") {
    const auto refused = [](util::HandedModel model) {
        const auto reason = util::CheckHandedModel(model);
        util::CloseHandedFiles(model);
        return reason;
    };
    const auto ok = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    {
        auto copy = ok;
        CHECK(util::CheckHandedModel(copy).empty());
        CHECK(copy.algorithm_code == "7982161");
    }

    auto wrong_code = test::MakeHandedModel("7982161", test::HandedConfig("9275710"));
    CHECK_THAT(refused(wrong_code), Catch::Matchers::ContainsSubstring("algorithm_code"));
    auto wrong_chip = test::MakeHandedModel("7982161", test::HandedConfig("7982161", "BM0000"));
    CHECK_THAT(refused(wrong_chip), Catch::Matchers::ContainsSubstring("chip_type"));
    auto no_network = test::MakeHandedModel(
        "7982161", test::HandedConfig("7982161", std::string(util::kModelChipLabel), ""));
    CHECK_THAT(refused(no_network), Catch::Matchers::ContainsSubstring("lists no network"));
    auto named_file = test::MakeHandedModel(
        "7982161",
        test::HandedConfig("7982161", std::string(util::kModelChipLabel), R"({"file_name":"other"})"));
    CHECK_THAT(refused(named_file), Catch::Matchers::ContainsSubstring("was not handed"));
    auto path_name = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    path_name.others.push_back(util::HandedFile{"../vocab.txt", test::SealedMemoryFile("v"), 1});
    CHECK_THAT(refused(path_name), Catch::Matchers::ContainsSubstring("plain data file name"));
    auto wrong_extension       = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    wrong_extension.model.name = "model.bin";
    CHECK_THAT(refused(wrong_extension), Catch::Matchers::ContainsSubstring("model file"));
    auto wrong_size = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    wrong_size.model.bytes += 1;
    CHECK_THAT(refused(wrong_size), Catch::Matchers::ContainsSubstring("bytes"));
    auto other_chip_role = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    other_chip_role.role = "vision-7982161-elsewhere";
    CHECK_THAT(refused(other_chip_role), Catch::Matchers::ContainsSubstring("this build is for"));
    auto letters = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    letters.role = "vision-79a-" + std::string(util::kModelChip);
    CHECK_THAT(refused(letters), Catch::Matchers::ContainsSubstring("algorithm code"));
    auto unsealed = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    close(unsealed.model.fd);
    unsealed.model.fd = test::SealedMemoryFile("weights", false);
    CHECK_THAT(refused(unsealed), Catch::Matchers::ContainsSubstring("not sealed"));
    auto ordinary = test::MakeHandedModel("7982161", test::HandedConfig("7982161"));
    close(ordinary.model.fd);
    const auto path = std::filesystem::temp_directory_path() / "anet-vision-ordinary-model";
    std::ofstream(path) << "weights";
    ordinary.model.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK_THAT(refused(ordinary), Catch::Matchers::ContainsSubstring("sealable"));
    std::filesystem::remove(path);
    for (auto* file : {&ok.config, &ok.model}) {
        close(file->fd);
    }
}

TEST_CASE("A model's other files are found by name only among the files handed with it",
          "[model-service][handed-models][multi-file]") {
    const auto chip = std::string(util::kModelChipLabel);
    auto ocr        = test::MakeHandedModel(
        "7982161",
        test::HandedConfig(
            "7982161", chip,
            R"({"file_name":"","params":{"character_table_file":"table.txt"}},{"file_name":"head.)" +
                std::string(util::kModelFileExt).substr(1) + R"("})"));
    ocr.others.push_back(
        util::HandedFile{"head" + std::string(util::kModelFileExt), test::SealedMemoryFile("h"), 1});
    ocr.others.push_back(util::HandedFile{"table.txt", test::SealedMemoryFile("abc"), 3});
    REQUIRE(util::CheckHandedModel(ocr).empty());
    auto other = test::MakeHandedModel("9275710", test::HandedConfig("9275710"));
    other.others.push_back(util::HandedFile{"vocab.txt", test::SealedMemoryFile("v"), 1});
    REQUIRE(util::CheckHandedModel(other).empty());
    const auto ocr_model   = ocr.model.Path();
    const auto ocr_table   = ocr.others[1].Path();
    const auto other_model = other.model.Path();
    const auto other_vocab = other.others[0].Path();
    ScopedHandedModels handed({std::move(ocr), std::move(other)});

    CHECK(util::HandedModels::SiblingPath(ocr_model, "table.txt") == ocr_table);
    CHECK(util::HandedModels::SiblingPath(other_model, "vocab.txt") == other_vocab);
    CHECK(util::HandedModels::SiblingPath(ocr_model, "vocab.txt").empty());
    CHECK(util::HandedModels::SiblingPath(other_model, "table.txt").empty());
    CHECK(util::HandedModels::SiblingPath("/etc/passwd", "table.txt").empty());

    ModelServiceImpl service;
    std::string cfg, model, table;
    REQUIRE(service.GetModelCfg("7982161", cfg, model, table));
    CHECK(model == ocr_model);
    CHECK(table == ocr_table);
    CHECK_FALSE(service.GetModelCfg("9275710", cfg, model, table));
}
