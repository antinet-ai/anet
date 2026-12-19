#pragma once

#include <openvino/runtime/tensor.hpp>
#include <cstdint>
#include <optional>
#include <filesystem>

namespace utils {
struct ImageSize {
    int32_t width;
    int32_t height;
};

ov::Tensor load_image(const std::filesystem::path& image_path, std::optional<ImageSize> target_size = std::nullopt);
std::vector<ov::Tensor> load_images(const std::filesystem::path& image_path, std::optional<ImageSize> target_size = std::nullopt);
}
