#pragma once

#include <cstdint>

namespace anet::vision::app::constants {

// --- Log Configuration ---
constexpr uint32_t kMaxLogFileCount     = 20;
constexpr uint32_t kMaxLogFileKeepDays  = 30;
constexpr uint32_t kMaxLogFileSizeMb    = 20;
constexpr uint32_t kLogFlushIntervalSec = 1;

}  // namespace anet::vision::app::constants
