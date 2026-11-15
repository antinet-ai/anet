#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace anet::vision::util {

/// The chip this build runs models for, and the name a model's
/// `config.json` gives it (specs/0032, VMT-4).
inline constexpr std::string_view kModelChip        = ANET_VISION_MODEL_CHIP;
inline constexpr std::string_view kModelChipLabel   = ANET_VISION_MODEL_CHIP_LABEL;
inline constexpr std::size_t kMaxHandedModels       = 32;
inline constexpr std::string_view kModelConfigFile  = "config.json";
inline constexpr std::uint64_t kMaxModelConfigBytes = 1ULL << 20;
/// The most data files of one model: the model file and the others
/// (specs/0041, VMF-1).
inline constexpr std::size_t kMaxModelDataFiles = 16;

/// One file of a handed model: the sealed copy the service verified, which
/// this process reads only through its own descriptor.
struct HandedFile {
    std::string name;
    int fd{-1};
    std::uint64_t bytes{0};

    [[nodiscard]] std::string Path() const;
};

struct HandedModel {
    std::string role;
    std::string digest;
    std::string signer;
    std::uint64_t version{0};
    std::string algorithm_code;
    HandedFile config;
    HandedFile model;
    /// The other files the model reads beside its weights (specs/0041).
    std::vector<HandedFile> others;
};

/// Why a handed model cannot be used by this build, or an empty string when
/// it can. Fills in the model's algorithm code from its role.
[[nodiscard]] std::string CheckHandedModel(HandedModel& model);

/// Closes every descriptor of a model that will not be installed.
void CloseHandedFiles(HandedModel& model);

/// The whole `config.json` of a handed model, read through its descriptor.
[[nodiscard]] std::string ReadHandedConfig(const HandedModel& model);

/// The models the service handed over at start, the only models this
/// process may load (specs/0032, VMT-10). Installed once before any service
/// starts; the descriptors stay open for the life of the set.
class HandedModels {
public:
    explicit HandedModels(std::vector<HandedModel> models);
    ~HandedModels();
    HandedModels(const HandedModels&)            = delete;
    HandedModels& operator=(const HandedModels&) = delete;

    static void Install(std::shared_ptr<const HandedModels> models);
    [[nodiscard]] static std::shared_ptr<const HandedModels> Current();

    [[nodiscard]] const HandedModel* Find(const std::string& algorithm_code) const;

    /// The path of the file named `name` handed with the model that
    /// `handed_path` is a file of, or an empty string when that model holds
    /// no such file (specs/0041, VMF-5). Nothing outside a model's own set
    /// is ever answered.
    [[nodiscard]] static std::string SiblingPath(const std::string& handed_path, const std::string& name);
    [[nodiscard]] const std::vector<HandedModel>& All() const {
        return models_;
    }

private:
    std::vector<HandedModel> models_;
};

}  // namespace anet::vision::util
