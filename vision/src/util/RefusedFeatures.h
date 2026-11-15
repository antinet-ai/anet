#pragma once

#include <string_view>

namespace anet::vision::refused {

inline constexpr std::string_view kModelBundles =
    "Refused: models reach this engine only as signed bundles, imported with `anet vision import` and made "
    "active with `anet vision models activate`";

inline constexpr std::string_view kModelProtectionProvisioning =
    "Refused: model-protection certificates are installed on the device with anet-vision-model-provision; "
    "see TODO.md, Model-protection source";

inline constexpr std::string_view kUpgrades =
    "Refused: upgrades are applied only as signed updates, which specs/0036 adds";

inline constexpr bool kHostChangesAllowed = false;

inline constexpr std::string_view kHostChanges =
    "Refused: anet-vision runs under the engine's account and changes nothing on the host; "
    "network, time, reboot, reset, restart schedule, run mode, watchdog and alarm outputs come back "
    "through the privileged helper of specs/0039";

inline constexpr std::string_view kNetworkFeatures =
    "Refused: GB28181 and live view need a network listener, which specs/0035 adds through anet-serve";

}  // namespace anet::vision::refused
