// SystemTime — System time

#include "platform/SystemTime.h"

#include "util/HostChanges.h"
#include "util/Log.h"

namespace anet::vision::platform {
anet::vision::util::ErrorEnum SetSystemTime(int64_t timestamp_ms) {
    // The clock is set by the privileged host helper, asked through the
    // service, which records who asked (specs/0039, HHL-6).
    const auto outcome =
        anet::vision::util::host::Ask({{"change", "time"}, {"unix_seconds", timestamp_ms / 1000}});
    if (!outcome.done) {
        LOG_ERRO("Setting the system time to {} was not done: {}", timestamp_ms, outcome.error);
        return anet::vision::util::ErrorEnum::Failed;
    }
    return anet::vision::util::ErrorEnum::Success;
}
}  // namespace anet::vision::platform
