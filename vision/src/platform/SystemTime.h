// System time

#pragma once

#include <cstdint>

#include "util/ErrorCode.h"

namespace anet::vision::platform {

// Set system time, timestamp_ms is the millisecond timestamp
anet::vision::util::ErrorEnum SetSystemTime(int64_t timestamp_ms);

}  // namespace anet::vision::platform
