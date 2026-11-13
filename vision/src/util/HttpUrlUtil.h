#pragma once

#include <string_view>

namespace anet::vision::util {

[[nodiscard]] bool IsValidHttpUrl(std::string_view url);

}  // namespace anet::vision::util
