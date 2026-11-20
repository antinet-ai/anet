#pragma once

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace anet::vision::util::host {

/// The service's answer to one host change (specs/0039, HHL-5): done, or why
/// not.
struct Outcome {
    bool done{false};
    std::string error;
};

/// Sends a change with the request it serves, if any, and waits for the
/// service's answer. The service channel installs it when it attaches.
using Sender = std::function<Outcome(const nlohmann::json& change, std::optional<std::uint64_t> serving)>;

void Install(Sender sender);

/// Asks the service for `change` on behalf of the request this thread is
/// serving, or of the worker itself. Changes nothing on the host here.
Outcome Ask(const nlohmann::json& change);

/// Marks the request the current thread serves for the length of a scope,
/// so a host change made while serving it is recorded against its caller.
class ServingScope {
public:
    explicit ServingScope(std::uint64_t request);
    ~ServingScope();
    ServingScope(const ServingScope&)            = delete;
    ServingScope& operator=(const ServingScope&) = delete;

private:
    std::optional<std::uint64_t> previous_;
};

}  // namespace anet::vision::util::host
