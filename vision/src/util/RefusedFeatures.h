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
    "Refused: the vision tier is updated only with the engine, as a signed release applied with "
    "`anet update` (specs/0036)";

inline constexpr bool kHostChangesAllowed = false;

inline constexpr std::string_view kHostChanges =
    "Refused: anet-vision runs under the engine's account and changes nothing on the host; "
    "network, time, reboot, reset, restart schedule, run mode, watchdog and alarm outputs come back "
    "through the privileged helper of specs/0039";

inline constexpr std::string_view kNetworkFeatures =
    "Refused: GB28181 needs a network listener and the site's choice, which specs/0044 adds through "
    "anet-serve";

inline constexpr std::string_view kLiveStreamControl =
    "Refused: a live view streams through /v1/vision/live for as long as its connection stays open; "
    "nothing keeps it alive or stops it here (specs/0043)";

}  // namespace anet::vision::refused
