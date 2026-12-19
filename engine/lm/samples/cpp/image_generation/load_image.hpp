#pragma once

#include <openvino/runtime/tensor.hpp>
#include <filesystem>

namespace utils {
ov::Tensor load_image(const std::filesystem::path& image_path);
}
