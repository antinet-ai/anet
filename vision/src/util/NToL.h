// Network to local byte order conversion utility.

#pragma once

#include <cstddef>

namespace anet::vision::util {

void LtonConvert(void* data, size_t length);

}  // namespace anet::vision::util
