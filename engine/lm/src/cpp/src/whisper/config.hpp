#pragma once

#include <filesystem>

namespace ov {
namespace anet_lm {

/**
 * @brief Structure to keep whisper config parameters.
 */
class WhisperConfig {
public:
    explicit WhisperConfig(const std::filesystem::path& json_path);

    size_t max_source_positions = 1500;
};

}  // namespace anet_lm
}  // namespace ov
