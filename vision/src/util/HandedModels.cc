#include "util/HandedModels.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <mutex>

#include "nlohmann/json.hpp"
#include "util/NnBackendConstants.h"

namespace anet::vision::util {
namespace {

    constexpr std::string_view kRolePrefix = "vision-";
    constexpr std::size_t kMaxCodeDigits   = 16;

    std::mutex& InstalledMutex() {
        static std::mutex mutex;
        return mutex;
    }

    std::shared_ptr<const HandedModels>& Installed() {
        static std::shared_ptr<const HandedModels> installed =
            std::make_shared<const HandedModels>(std::vector<HandedModel>{});
        return installed;
    }

    bool EndsWith(std::string_view text, std::string_view ending) {
        return text.size() >= ending.size() && text.substr(text.size() - ending.size()) == ending;
    }

    bool IsPlainFileName(std::string_view name) {
        if (name.empty() || name.front() == '.' || name.size() > 128) {
            return false;
        }
        for (const unsigned char character : name) {
            const bool allowed = (character >= 'a' && character <= 'z') ||
                                 (character >= 'A' && character <= 'Z') ||
                                 (character >= '0' && character <= '9') || character == '.' ||
                                 character == '_' || character == '-';
            if (!allowed) {
                return false;
            }
        }
        return true;
    }

    /// A descriptor the service sealed against every change, of the size it
    /// announced, so the bytes read here are the bytes it verified.
    std::string CheckSealedFile(const HandedFile& file) {
        constexpr int kAllSeals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
        const int seals         = fcntl(file.fd, F_GET_SEALS);
        if (seals < 0) {
            return file.name + " is not a sealable in-memory file: " + std::strerror(errno);
        }
        if ((seals & kAllSeals) != kAllSeals) {
            return file.name + " is not sealed against every change";
        }
        struct stat status {};
        if (fstat(file.fd, &status) != 0 || !S_ISREG(status.st_mode)) {
            return file.name + " is not a regular file";
        }
        if (static_cast<std::uint64_t>(status.st_size) != file.bytes) {
            return file.name + " holds " + std::to_string(status.st_size) + " bytes, and the service sent " +
                   std::to_string(file.bytes);
        }
        return {};
    }

    std::string CheckConfig(const HandedModel& model) {
        const auto document = nlohmann::json::parse(ReadHandedConfig(model), nullptr, false);
        if (!document.is_object()) {
            return "config.json is not a JSON object";
        }
        const auto text = [&document](const char* field) -> std::string {
            const auto it = document.find(field);
            return it != document.end() && it->is_string() ? it->get<std::string>() : std::string{};
        };
        if (text("algorithm_code") != model.algorithm_code) {
            return "config.json names algorithm_code " + text("algorithm_code") + ", and the role names " +
                   model.algorithm_code;
        }
        if (text("chip_type") != kModelChipLabel) {
            return "config.json names chip_type " + text("chip_type") + ", and this build is for " +
                   std::string(kModelChipLabel);
        }
        const auto networks = document.find("models");
        if (networks == document.end() || !networks->is_array() || networks->empty()) {
            return "config.json lists no network";
        }
        const auto holds = [&model](const std::string& name) {
            if (name.empty() || name == model.model.name) {
                return true;
            }
            for (const auto& other : model.others) {
                if (other.name == name) {
                    return true;
                }
            }
            return false;
        };
        for (const auto& network : *networks) {
            if (!network.is_object()) {
                return "config.json lists a network that is not an object";
            }
            const auto params = network.find("params");
            for (const auto* named :
                 {network.contains("file_name") ? &network.at("file_name") : nullptr,
                  params != network.end() && params->is_object() && params->contains("character_table_file")
                      ? &params->at("character_table_file")
                      : nullptr}) {
                if (named != nullptr && (!named->is_string() || !holds(named->get<std::string>()))) {
                    return "config.json names " + named->dump() + ", which was not handed with the model";
                }
            }
        }
        return {};
    }

}  // namespace

std::string HandedFile::Path() const {
    return "/proc/self/fd/" + std::to_string(fd);
}

std::string CheckHandedModel(HandedModel& model) {
    if (model.role.rfind(kRolePrefix, 0) != 0) {
        return "the role " + model.role + " is not a vision role";
    }
    const auto rest      = std::string_view(model.role).substr(kRolePrefix.size());
    const auto separator = rest.rfind('-');
    if (separator == std::string_view::npos) {
        return "the role " + model.role + " names no chip";
    }
    const auto code = rest.substr(0, separator);
    const auto chip = rest.substr(separator + 1);
    bool digits     = !code.empty() && code.size() <= kMaxCodeDigits;
    for (const char character : code) {
        digits = digits && character >= '0' && character <= '9';
    }
    if (!digits) {
        return "the role " + model.role + " names no algorithm code of 1 to 16 digits";
    }
    if (chip != kModelChip) {
        return "the role " + model.role + " is for " + std::string(chip) + ", and this build is for " +
               std::string(kModelChip);
    }
    model.algorithm_code = std::string(code);
    if (model.config.name != kModelConfigFile) {
        return "the first file is " + model.config.name + ", not config.json";
    }
    if (!IsPlainFileName(model.model.name) || !EndsWith(model.model.name, kModelFileExt)) {
        return "the model file " + model.model.name + " is not a plain " + std::string(kModelFileExt) +
               " file name";
    }
    if (model.config.bytes > kMaxModelConfigBytes) {
        return "config.json is larger than 1 MiB";
    }
    if (model.others.size() + 1 > kMaxModelDataFiles) {
        return "more than 16 data files were handed with the model";
    }
    std::vector<const HandedFile*> files{&model.config, &model.model};
    for (const auto& other : model.others) {
        if (!IsPlainFileName(other.name) || other.name == kModelConfigFile) {
            return "the handed file " + other.name + " does not have a plain data file name";
        }
        for (const auto* earlier : files) {
            if (earlier->name == other.name) {
                return "the file " + other.name + " was handed twice";
            }
        }
        files.push_back(&other);
    }
    for (const auto* file : files) {
        auto reason = CheckSealedFile(*file);
        if (!reason.empty()) {
            return reason;
        }
    }
    return CheckConfig(model);
}

std::string ReadHandedConfig(const HandedModel& model) {
    std::string bytes(static_cast<std::size_t>(model.config.bytes), '\0');
    std::size_t filled = 0;
    while (filled < bytes.size()) {
        const auto count =
            pread(model.config.fd, bytes.data() + filled, bytes.size() - filled, static_cast<off_t>(filled));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            throw std::runtime_error("config.json of bundle " + model.digest + " could not be read");
        }
        filled += static_cast<std::size_t>(count);
    }
    return bytes;
}

HandedModels::HandedModels(std::vector<HandedModel> models) : models_(std::move(models)) {}

HandedModels::~HandedModels() {
    for (auto& model : models_) {
        CloseHandedFiles(model);
    }
}

void HandedModels::Install(std::shared_ptr<const HandedModels> models) {
    std::lock_guard<std::mutex> lock(InstalledMutex());
    Installed() = std::move(models);
}

std::shared_ptr<const HandedModels> HandedModels::Current() {
    std::lock_guard<std::mutex> lock(InstalledMutex());
    return Installed();
}

std::string HandedModels::SiblingPath(const std::string& handed_path, const std::string& name) {
    const auto handed = Current();
    if (!handed) {
        return {};
    }
    for (const auto& model : handed->All()) {
        bool member = model.config.Path() == handed_path || model.model.Path() == handed_path;
        for (const auto& other : model.others) {
            member = member || other.Path() == handed_path;
        }
        if (!member) {
            continue;
        }
        if (model.model.name == name) {
            return model.model.Path();
        }
        for (const auto& other : model.others) {
            if (other.name == name) {
                return other.Path();
            }
        }
        return {};
    }
    return {};
}

void CloseHandedFiles(HandedModel& model) {
    for (auto* file : {&model.config, &model.model}) {
        if (file->fd >= 0) {
            close(file->fd);
            file->fd = -1;
        }
    }
    for (auto& other : model.others) {
        if (other.fd >= 0) {
            close(other.fd);
            other.fd = -1;
        }
    }
}

const HandedModel* HandedModels::Find(const std::string& algorithm_code) const {
    for (const auto& model : models_) {
        if (model.algorithm_code == algorithm_code) {
            return &model;
        }
    }
    return nullptr;
}

}  // namespace anet::vision::util
