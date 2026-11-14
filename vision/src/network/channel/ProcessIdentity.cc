#include "network/channel/ProcessIdentity.h"

#include <sys/syscall.h>
#include <unistd.h>

#include <fstream>
#include <sstream>
#include <string>

namespace anet::vision::network::channel {
namespace {
    constexpr int kStartTimeField      = 22;
    constexpr int kFirstFieldAfterName = 3;
}  // namespace

std::optional<std::uint64_t> ReadCreationStamp(pid_t pid) {
    std::ifstream file("/proc/" + std::to_string(pid) + "/stat");
    std::string record;
    if (!file || !std::getline(file, record)) {
        return std::nullopt;
    }
    const auto name_end = record.rfind(')');
    if (name_end == std::string::npos) {
        return std::nullopt;
    }
    std::istringstream fields(record.substr(name_end + 1));
    std::string field;
    for (int index = kFirstFieldAfterName; index <= kStartTimeField; ++index) {
        if (!(fields >> field)) {
            return std::nullopt;
        }
    }
    try {
        std::size_t parsed = 0;
        const auto value   = std::stoull(field, &parsed);
        if (parsed != field.size() || value == 0) {
            return std::nullopt;
        }
        return value;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

int OpenProcessDescriptor(pid_t pid) {
    return static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
}

}  // namespace anet::vision::network::channel
