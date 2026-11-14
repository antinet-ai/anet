#pragma once

#include <sys/types.h>

#include <cstdint>
#include <optional>

namespace anet::vision::network::channel {

struct ProcessIdentity {
    std::uint32_t process_id{0};
    std::uint64_t creation_stamp{0};
};

[[nodiscard]] std::optional<std::uint64_t> ReadCreationStamp(pid_t pid);

[[nodiscard]] int OpenProcessDescriptor(pid_t pid);

}  // namespace anet::vision::network::channel
