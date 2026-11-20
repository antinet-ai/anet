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
    "Refused: anet-vision changes the host only through the privileged host helper of specs/0039, "
    "which makes address, DNS, clock, reboot and alarm output changes; NTP synchronisation and the "
    "hardware watchdog belong to the host's own services";

inline constexpr std::string_view kGb28181Off =
    "Refused: GB28181 is not switched on; a site admin names its SIP and media addresses with "
    "`anet vision listeners gb28181 <sip ip:port> <media ip:port>` (specs/0044)";

inline constexpr std::string_view kLiveStreamControl =
    "Refused: a live view streams through /v1/vision/live for as long as its connection stays open; "
    "nothing keeps it alive or stops it here (specs/0043)";

}  // namespace anet::vision::refused
