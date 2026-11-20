#include "util/HostChanges.h"

#include <mutex>
#include <utility>

namespace anet::vision::util::host {
namespace {
    std::mutex& SenderMutex() {
        static std::mutex mutex;
        return mutex;
    }
    Sender& Installed() {
        static Sender sender;
        return sender;
    }
    thread_local std::optional<std::uint64_t> serving;
}  // namespace

void Install(Sender sender) {
    std::lock_guard<std::mutex> lock(SenderMutex());
    Installed() = std::move(sender);
}

Outcome Ask(const nlohmann::json& change) {
    Sender sender;
    {
        std::lock_guard<std::mutex> lock(SenderMutex());
        sender = Installed();
    }
    if (!sender) {
        return {false, "no service channel is attached to ask for a host change"};
    }
    return sender(change, serving);
}

ServingScope::ServingScope(std::uint64_t request) : previous_(serving) {
    serving = request;
}

ServingScope::~ServingScope() {
    serving = previous_;
}

}  // namespace anet::vision::util::host
