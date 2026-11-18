# Antinet micro runtime — CMake Build

Requires **CMake >= 3.23** (3.25+ for `cmake --workflow` presets), a **C++17** compiler (`C` and
`ASM` enabled on demand only when override sources include `.c`/`.S` files), and **Python 3**
(stdlib only for `.tflite`/`.wav`/`.csv`; `Pillow` for `ANET_MICRO_RUNTIME_BUILD_EXAMPLES=ON`, `numpy` for
`ANET_MICRO_RUNTIME_BUILD_INTEGRATION_TESTS=ON`).

ANET_MICRO_RUNTIME (`project(anet_micro_runtime)`) provides a **pure library CMake build** for downstream firmware, RTOS, and
application integration (`add_subdirectory` and `find_package(anet_micro_runtime)`) as well as standalone host
unit testing:
- **Zero network access in CMake**: Dependencies (`flatbuffers`, `kissfft`, and optional vendor
  DSP/NPU SDKs) are resolved strictly from parent CMake targets, local directories (`ANET_MICRO_RUNTIME_DEPS_DIR`
  / `ANET_MICRO_RUNTIME_*_DIR`), or `find_package(flatbuffers CONFIG)`.
- **Bring-your-own toolchain & BSP**: Cross-compiled firmware projects supply their own
  `CMAKE_TOOLCHAIN_FILE`, board BSP/linker scripts, and vendor SDK targets (`cmsis-nn`,
  `ethosu_core_driver`, or `ANET_MICRO_RUNTIME_BACKEND_TARGETS`), while ANET_MICRO_RUNTIME specializes kernel and platform
  sources without mutating global flags or forcing `CXX_EXTENSIONS OFF`.
- **Direct source & test discovery**: Library sources, `FILE_SET HEADERS`, and CTest targets are
  discovered directly by `cmake/anet_micro_runtime_sources.cmake` (`CONFIGURE_DEPENDS`) without a separate codegen
  step.

## Quick Start (Standalone Host Build & CI Tests)

Populate a local dependencies directory once via `cmake/download_deps.py` (pinned to `MODULE.bazel`
SHA-256 digests), then run any preset from `CMakePresets.json`:

```bash
export ANET_MICRO_RUNTIME_DEPS_DIR="$PWD/build/deps"
python3 cmake/download_deps.py "$ANET_MICRO_RUNTIME_DEPS_DIR"
cmake --workflow --preset default
```

Presets: `default` (`RelWithDebInfo` + unit/example tests), `debug` (`Debug` + `-Werror` + tests),
`core-only` (`MinSizeRel` `anet_micro_runtime::micro` without `anet_micro_runtime::signal` or KissFFT), and `ci`
(`RelWithDebInfo` + `-Werror` + unit/example tests).

To run the full out-of-tree CI test suite (downloading dependencies into a temporary directory so
the repository stays clean):

```bash
anet_runtime/micro/tools/ci_build/test_cmake.sh           # runs ci, compression_debug, core_only, interop
anet_runtime/micro/tools/ci_build/test_cmake.sh ci        # single mode
```

## Directory Layout

```text
CMakeLists.txt                       Options, local deps, targets (anet_micro_runtime::micro, anet_micro_runtime::signal), CTest & install
CMakePresets.json                    Host configure, build, test, and workflow presets
cmake/
  README.md                          CMake build documentation
  download_deps.py                   Standalone FlatBuffers & KissFFT fetcher for host testing/CI
  anet_micro_runtime_codegen.cmake                 Public anet_micro_runtime_target_embed_assets() model/asset codegen module
  anet_micro_runtime_config.cmake.in               Relocatable find_package(anet_micro_runtime) config template
  anet_micro_runtime_sources.cmake                 Source, FILE_SET HEADERS, and CTest target discovery
  tests/                             Consumer project (CMakeLists.txt, consumer_main.cc) for package smoke tests
anet_runtime/micro/tools/ci_build/
  test_cmake.sh                      Out-of-tree CI build, CTest, and package/interop runner
```

## Public Targets & Helpers

- `anet_micro_runtime::micro` — Core interpreter, arena allocator, public headers (`FILE_SET HEADERS`), and
  reference or specialized kernels.
- `anet_micro_runtime::signal` — Audio/DSP signal kernels (`ANET_MICRO_RUNTIME_ENABLE_SIGNAL=ON`); KissFFT is linked `PRIVATE`
  and never leaked into consumer include paths or exports.
- `anet_micro_runtime::test_support` — Unit test harness (`KernelRunner`, `testing::` mocks); always defined
  (`EXCLUDE_FROM_ALL`) for ANET_MICRO_RUNTIME and downstream custom-op tests.
- `anet_micro_runtime_target_embed_assets(<target> <PRIVATE|PUBLIC> [FILES] <asset1> ...)` — Converts
  `.tflite`, `.wav`, `.bmp`, `.csv`, and `.npy` files into deduplicated `alignas(16)` C++ `OBJECT`
  libraries and attaches them onto `<target>` (in both `add_subdirectory` and `find_package(anet_micro_runtime)`).

## Consuming ANET_MICRO_RUNTIME in Downstream Projects

### 1. Portable `add_subdirectory` (Host, Zephyr, Pico SDK, ESP-IDF, Generic MCU)

`ANET_MICRO_RUNTIME_BUILD_TESTS`, `ANET_MICRO_RUNTIME_ENABLE_SIGNAL`, and `ANET_MICRO_RUNTIME_INSTALL` default to `OFF` when consumed as a
subproject (`zephyr_interface` is linked automatically when present):

```cmake
add_subdirectory(third_party/anet_runtime-micro)
target_link_libraries(my_firmware PRIVATE anet_micro_runtime::micro)
anet_micro_runtime_target_embed_assets(my_firmware PRIVATE models/keyword_model.tflite)
```

> **FlatBuffers version mismatch (`static_assert`):** Checked-in `*_generated.h` headers assert
> FlatBuffers `25.9.23`. If your project supplies a different FlatBuffers version, pass
> `-DANET_MICRO_RUNTIME_FLATC_EXECUTABLE=/path/to/flatc` matching your FlatBuffers headers to regenerate the
> schemas at build time.

### 2. Firmware with Hardware-Optimized Kernels (`CMSIS-NN`, `Ethos-U`, `Xtensa`, `Hexagon`, Custom NPU)

Supply your firmware's `CMAKE_TOOLCHAIN_FILE` (setting target CPU/ABI flags such as `-mcpu`,
`-mfloat-abi`, or DSP core flags) and vendor SDK target(s) in the parent project, then configure
ANET_MICRO_RUNTIME's specialization. For Xtensa, Hexagon, or custom SDKs, pass parent target(s) via
`ANET_MICRO_RUNTIME_BACKEND_TARGETS` (Xtensa targets should define `-DHIFI3`, `-DHIFI4`, `-DHIFI5`, or
`-DVISION_P6` via `ANET_MICRO_RUNTIME_BACKEND_TARGETS`):

```cmake
add_subdirectory(third_party/cmsis-nn)             # defines `cmsis-nn`
add_subdirectory(third_party/ethos-u-core-driver)  # defines `ethosu_core_driver`
set(ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS cmsis_nn)
set(ANET_MICRO_RUNTIME_CO_PROCESSOR ethos_u)
set(ANET_MICRO_RUNTIME_SYSTEM_TARGET cortex_m_generic)
add_subdirectory(third_party/anet_runtime-micro)
target_link_libraries(my_firmware PRIVATE anet_micro_runtime::micro)
```

Firmware builds using `-Os` (`MinSizeRel`) globally can selectively compile ANET_MICRO_RUNTIME kernels at `-O2`:

```cmake
get_target_property(_srcs anet_micro_runtime_micro SOURCES)
list(FILTER _srcs INCLUDE REGEX "/kernels/")
set_source_files_properties(${_srcs} TARGET_DIRECTORY anet_micro_runtime_micro
  PROPERTIES COMPILE_OPTIONS "-O2")
```

### 3. `cmake --install` and `find_package(anet_micro_runtime)`

Parent projects enabling `ANET_MICRO_RUNTIME_INSTALL=ON` while linking in-tree dependency targets (`flatbuffers`,
`cmsis-nn`, `ANET_MICRO_RUNTIME_BACKEND_TARGETS`, etc.) must also `install(EXPORT ...)` those targets.

```cmake
# After: cmake --install build/default --prefix /tmp/anet_micro_runtime-install
find_package(anet_micro_runtime CONFIG REQUIRED COMPONENTS micro signal)
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE anet_micro_runtime::micro anet_micro_runtime::signal)
anet_micro_runtime_target_embed_assets(my_app PRIVATE models/keyword_model.tflite)
```

## Key Build Options

| Option | Default | Description |
|---|---|---|
| `ANET_MICRO_RUNTIME_DEPS_DIR` | `"$ENV{ANET_MICRO_RUNTIME_DEPS_DIR}"` | Optional base directory containing local `flatbuffers` / `kissfft` |
| `ANET_MICRO_RUNTIME_FLATBUFFERS_DIR` / `ANET_MICRO_RUNTIME_KISSFFT_DIR` | `""` | Explicit local paths to FlatBuffers or KissFFT |
| `ANET_MICRO_RUNTIME_FLATC_EXECUTABLE` | `""` | Explicit `flatc` binary to regenerate `*_generated.h` when FlatBuffers `!= 25.9.23` |
| `ANET_MICRO_RUNTIME_ENABLE_SIGNAL` | `${PROJECT_IS_TOP_LEVEL}` | Build `anet_micro_runtime::signal` (requires local KissFFT >= 131.1.0 or target `anet_micro_runtime::kissfft`) |
| `ANET_MICRO_RUNTIME_ENABLE_COMPRESSION` | `OFF` | Enable LUT weight decompression (`reference` and `xtensa` kernels) |
| `ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS` | `OFF` | Define `ANET_RUNTIME_STRIP_ERROR_STRINGS` to reduce binary size |
| `ANET_MICRO_RUNTIME_EXCLUDE_SYSTEM_IMPL` | `OFF` | Omit default `debug_log`/`micro_time`/`system_setup` sources |
| `ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE` | `${CMAKE_CROSSCOMPILING}` | Define `ANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE` to omit virtual `operator delete` |
| `ANET_MICRO_RUNTIME_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors (`-Werror` / `/WX`) |
| `ANET_MICRO_RUNTIME_LINK_LIBM` | `ON` (`OFF` on `ARMClang`, `MSVC`, Zephyr) | Link `-lm` publicly on `anet_micro_runtime::micro` (disable for `-nostdlib` builds) |
| `ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS` | `""` | Specialized kernel backend (`cmsis_nn`, `xtensa`, `hexagon`) |
| `ANET_MICRO_RUNTIME_CO_PROCESSOR` | `""` | Co-processor backend (`ethos_u`) |
| `ANET_MICRO_RUNTIME_SYSTEM_TARGET` | `""` | Platform override directory under `anet_runtime/micro/` (e.g., `cortex_m_generic`) |
| `ANET_MICRO_RUNTIME_BACKEND_TARGETS` | `""` | Semicolon-separated parent CMake target(s) providing vendor DSP/NPU headers, defines, & libs |
| `ANET_MICRO_RUNTIME_EXTERNAL_KERNEL_DIR` | `""` | Semicolon-separated out-of-tree directory(ies) of custom/vendor kernel overrides |
| `ANET_MICRO_RUNTIME_OPTIMIZE_KERNELS_FOR` | `"SPEED"` | Kernel scratch-buffer tradeoff (`SPEED` or `SIZE`) |
| `ANET_MICRO_RUNTIME_BUILD_TESTS` / `ANET_MICRO_RUNTIME_BUILD_EXAMPLES` | `${PROJECT_IS_TOP_LEVEL}` | Build unit and example test targets |
| `ANET_MICRO_RUNTIME_BUILD_INTEGRATION_TESTS` | `OFF` | Build SeaNet integration tests (requires `ANET_MICRO_RUNTIME_ENABLE_SIGNAL=ON`) |
| `ANET_MICRO_RUNTIME_EXCLUDED_TESTS` | `""` | Semicolon-separated list of test target names to exclude |
| `ANET_MICRO_RUNTIME_INSTALL` | `${PROJECT_IS_TOP_LEVEL}` | Enable `cmake --install` (`FILE_SET HEADERS`) and `anet_micro_runtime-config.cmake` export |
