#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace anet::vision::service::gb {
// Private, atomically written settings sealed with util::secrets under the
// key the service derives from the site key (specs/0044, GBR-6); no key is
// stored beside them.
class ConfigStore {
public:
    explicit ConfigStore(std::string directory);
    nlohmann::json Load();
    void Save(const nlohmann::json& config) const;

private:
    std::string directory_;
};
}  // namespace anet::vision::service::gb
