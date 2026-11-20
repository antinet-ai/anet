#include "service/gb28181/impl/GbConfigStore.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "service/gb28181/impl/GbSipProtocol.h"
#include "util/SecretBox.h"

namespace anet::vision::service::gb {
namespace {
    void Write(const std::string& path, const std::string& data) {
        const auto temporary = path + "." + RandomHex();
        const int fd = open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0)
            throw std::runtime_error("storage_error");
        size_t offset = 0;
        while (offset < data.size()) {
            const auto count = write(fd, data.data() + offset, data.size() - offset);
            if (count <= 0) {
                close(fd);
                unlink(temporary.c_str());
                throw std::runtime_error("storage_error");
            }
            offset += count;
        }
        const bool synced = fsync(fd) == 0;
        close(fd);
        if (!synced || rename(temporary.c_str(), path.c_str()) != 0) {
            unlink(temporary.c_str());
            throw std::runtime_error("storage_error");
        }
        const int parent =
            open(std::filesystem::path(path).parent_path().c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (parent >= 0) {
            fsync(parent);
            close(parent);
        }
    }
    std::string Read(const std::string& path) {
        if (std::filesystem::file_size(path) > 1024 * 1024)
            throw std::runtime_error("storage_error");
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("storage_error");
        return {std::istreambuf_iterator<char>(input), {}};
    }
}  // namespace
ConfigStore::ConfigStore(std::string directory) : directory_(std::move(directory)) {}
nlohmann::json ConfigStore::Load() {
    std::filesystem::create_directories(directory_);
    if (chmod(directory_.c_str(), 0700) != 0)
        throw std::runtime_error("storage_error");
    // The imported store kept its own key beside the data; such a store is
    // refused rather than read, so no settings are trusted that the site key
    // did not seal.
    if (std::filesystem::exists(directory_ + "/key"))
        throw std::runtime_error(
            "storage_error: " + directory_ +
            "/key holds settings sealed without the site key; remove the folder to start again");
    const auto path = directory_ + "/settings.json";
    if (!std::filesystem::exists(path))
        return nlohmann::json::object();
    const auto envelope = nlohmann::json::parse(Read(path));
    if (!envelope.is_object() || envelope.value("version", 0) != 2 || !envelope.contains("sealed") ||
        !envelope["sealed"].is_string())
        throw std::runtime_error("storage_error: " + path + " is not sealed settings");
    return nlohmann::json::parse(util::secrets::Open(envelope["sealed"].get<std::string>()));
}
void ConfigStore::Save(const nlohmann::json& config) const {
    const nlohmann::json envelope{{"version", 2}, {"sealed", util::secrets::Seal(config.dump())}};
    Write(directory_ + "/settings.json", envelope.dump());
}
}  // namespace anet::vision::service::gb
