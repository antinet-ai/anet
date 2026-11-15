#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <stdexcept>
#include <string>

#include "util/HandedModels.h"
#include "util/NnBackendConstants.h"

namespace anet::vision::test {

/// An in-memory file holding `bytes`, sealed against every change as the
/// service's verified copies are, unless `seal` is false.
inline int SealedMemoryFile(const std::string& bytes, bool seal = true) {
    const int fd = memfd_create("anet-vision-test", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) {
        throw std::runtime_error("memfd_create failed");
    }
    std::size_t written = 0;
    while (written < bytes.size()) {
        const auto count = write(fd, bytes.data() + written, bytes.size() - written);
        if (count <= 0) {
            close(fd);
            throw std::runtime_error("the memory file could not be written");
        }
        written += static_cast<std::size_t>(count);
    }
    if (seal && fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL) != 0) {
        close(fd);
        throw std::runtime_error("the memory file could not be sealed");
    }
    return fd;
}

inline std::string HandedConfig(const std::string& code,
                                const std::string& chip_label = std::string(util::kModelChipLabel),
                                const std::string& networks   = R"({"name":"detector","file_name":""})") {
    return R"({"algorithm_code":")" + code + R"(","chip_type":")" + chip_label +
           R"(","model_type":"yolov8_det","version":"V1.0.0","models":[)" + networks +
           R"(],"labels":[{"id":"0","name":"person","threshold":[0.8,0.5]}]})";
}

inline std::string HandedRole(const std::string& code) {
    return "vision-" + code + "-" + std::string(util::kModelChip);
}

/// A handed model as the channel builds one, with sealed copies of its files.
inline util::HandedModel MakeHandedModel(const std::string& code, const std::string& config,
                                         const std::string& weights = "weights") {
    util::HandedModel model;
    model.role         = HandedRole(code);
    model.digest       = std::string(64, code.empty() ? '0' : code.back());
    model.signer       = "vendor";
    model.version      = 3;
    model.config.name  = std::string(util::kModelConfigFile);
    model.config.fd    = SealedMemoryFile(config);
    model.config.bytes = config.size();
    model.model.name   = std::string("model") + util::kModelFileExt;
    model.model.fd     = SealedMemoryFile(weights);
    model.model.bytes  = weights.size();
    return model;
}

}  // namespace anet::vision::test
