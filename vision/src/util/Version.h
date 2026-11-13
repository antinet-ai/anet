// Version information for the application.

#pragma once

namespace anet::vision::util {

#ifndef ANET_VISION_VERSION_MAJOR
#define ANET_VISION_VERSION_MAJOR 1
#endif
#ifndef ANET_VISION_VERSION_MINOR
#define ANET_VISION_VERSION_MINOR 1
#endif
#ifndef ANET_VISION_VERSION_PATCH
#define ANET_VISION_VERSION_PATCH 0
#endif
#ifndef ANET_VISION_VERSION_BUILD
#define ANET_VISION_VERSION_BUILD 0
#endif

constexpr int kVersionMajor = ANET_VISION_VERSION_MAJOR;
constexpr int kVersionMinor = ANET_VISION_VERSION_MINOR;
constexpr int kVersionPatch = ANET_VISION_VERSION_PATCH;
constexpr int kVersionBuild = ANET_VISION_VERSION_BUILD;

// Returns the application description string.
constexpr const char* GetProgramDesc() {
    return "Algorithm Analysis Engine";
}

// Returns the full version string, e.g. "Version 1.1.0.0 Mar 27 2026".
[[nodiscard]] const char* GetVersion();

// Returns the abbreviated version string, e.g. "V1.1.0.0".
[[nodiscard]] const char* GetAbbrVersion();

}  // namespace anet::vision::util
