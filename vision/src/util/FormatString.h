#pragma once

#include <cstddef>
#include <cstdio>
#include <tuple>
#include <utility>

#include "fmt/format.h"

namespace anet::vision::util {

// Expand and merge format parameters
template <typename S, typename T, size_t... N>
auto FormatStringExpand(const S& format, const T& t, std::integer_sequence<size_t, N...>) {
    return fmt::vformat(
        format, fmt::make_args_checked<std::decay_t<decltype(std::get<N>(t))>...>(format, std::get<N>(t)...));
}

// Format parameter count minus 1
template <typename S, typename... Args>
auto FormatString0(const S& format, const Args&... args) {
    return FormatStringExpand(format, std::tie(args...), std::make_index_sequence<sizeof...(args) - 1>());
}

// Expand and merge print parameters
template <typename S, typename T, size_t... N>
auto PrintStringExpand(FILE* file, const S& format, const T& t, std::integer_sequence<size_t, N...>) {
    if (!file)
        return;
    return fmt::vprint(
        file, format,
        fmt::make_args_checked<std::decay_t<decltype(std::get<N>(t))>...>(format, std::get<N>(t)...));
}

// Print parameter count minus 1
template <typename S, typename... Args>
auto PrintString0(FILE* file, const S& format, const Args&... args) {
    return PrintStringExpand(file, format, std::tie(args...),
                             std::make_index_sequence<sizeof...(args) - 1>());
}
}  // namespace anet::vision::util

#define ANET_VISION_FORMAT0(fmtstr, ...) anet::vision::util::FormatString0(FMT_STRING(fmtstr), __VA_ARGS__)
#define ANET_VISION_PRINT0(fmtstr, ...) anet::vision::util::PrintString0(stdout, FMT_STRING(fmtstr), __VA_ARGS__)
#define ANET_VISION_FPRINT0(file, fmtstr, ...) anet::vision::util::PrintString0(file, FMT_STRING(fmtstr), __VA_ARGS__)

// Format string
#define ANET_VISION_FORMAT(...) ANET_VISION_FORMAT0(__VA_ARGS__, 0)
// Output string to stdout
#define ANET_VISION_PRINT(...) ANET_VISION_PRINT0(__VA_ARGS__, 0)
// Output string to file
#define ANET_VISION_FPRINT(file, ...) ANET_VISION_FPRINT0(file, __VA_ARGS__, 0)
