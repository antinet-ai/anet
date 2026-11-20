// RebootManager implementation.
#include "platform/SystemReboot.h"

#include <sys/reboot.h>
#include <unistd.h>

#include <filesystem>
#include <thread>

#include "util/HostChanges.h"
#include "util/Log.h"
#include "util/TimingConstants.h"

namespace {

constexpr char kModelAuthorizationDirectory[] = "model-guard";

// Asks the privileged host helper, through the service, to reboot the box
// (specs/0039, HHL-6); the service records who asked.
void ImmReboot(const std::string& reason) {
    sync();
    const auto outcome =
        anet::vision::util::host::Ask({{"change", "reboot"}, {"reason", reason.substr(0, 64)}});
    if (!outcome.done) {
        LOG_ERRO("Reboot for \"{}\" was not done: {}", reason, outcome.error);
    }
}

}  // namespace

namespace anet::vision::platform {

std::error_code ClearFactoryResetData(const std::string& baseDir) {
    std::error_code ec;
    for (std::filesystem::directory_iterator entry(baseDir, ec), end; !ec && entry != end;) {
        const auto path = entry->path();
        entry.increment(ec);
        if (!ec && path.filename() != kModelAuthorizationDirectory) {
            std::filesystem::remove_all(path, ec);
        }
    }
    return ec;
}

RebootManager::~RebootManager() {
    std::lock_guard<std::mutex> lock(mtx_);
    JoinPendingLocked();
}

void RebootManager::JoinPendingLocked() {
    if (thread_.joinable()) {
        thread_.join();
    }
}

void RebootManager::Reboot(const std::string& reason) {
    LOG_INFO("REBOOT:{}", reason);
    sync();
    anet::vision::log::FlushLog();

    std::lock_guard<std::mutex> lock(mtx_);
    JoinPendingLocked();
    thread_ = std::thread([reason]() {
        std::this_thread::sleep_for(anet::vision::timing::kRebootGracePeriod);
        ImmReboot(reason);
    });
}

void RebootManager::Reset(const std::string& reason, const std::string& baseDir) {
    LOG_INFO("ResetSystem:{}", reason);
    sync();
    anet::vision::log::FlushLog();

    std::lock_guard<std::mutex> lock(mtx_);
    JoinPendingLocked();
    thread_ = std::thread([baseDir, reason]() {
        std::this_thread::sleep_for(anet::vision::timing::kServiceReadyDelay);
        LOG_INFO("Clearing factory-resettable data in: {}", baseDir);
        const auto ec = ClearFactoryResetData(baseDir);
        if (ec) {
            LOG_ERRO("Failed to clear resettable data in {}: {}", baseDir, ec.message());
        }

        ImmReboot(reason);
    });
}

}  // namespace anet::vision::platform
