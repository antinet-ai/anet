# 0007 Runtime bundle packaging

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The vendor side of specs/0005: producing the signed OpenVINO runtime bundle from Intel's archive for each platform, which specs/0005 left to the vendor's signing tool and TODO.md listed as a goal |
| Affects | `anet-decide` (new `package.rs`, `lib.rs`, `tests.rs`), `anet-sign` (`main.rs`, `Cargo.toml`) |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

One command turns an unpacked official OpenVINO archive into the signed runtime bundle the engine loads, choosing the right files and names for the platform from the archive itself, so a vendor never assembles a bundle by hand and the bundle the tests load is the bundle the vendor ships.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

- Read from specs/0005: the engine loads a flat bundle whose descriptor `runtime.json` names `load_order` (TBB, the core library, the C API library, in that order), `plugins_registry` and `openvino_version`; the registry names the CPU plugin by its bare file name next to the registry; the IR frontend must sit next to the core library under the name OpenVINO lists for (`libopenvino_ir_frontend` plus the platform's frontend suffix); and the libraries find each other by `SONAME`, install name or module name, which the bundle's file names must therefore be.
- Measured on the three archives unpacked here (macOS arm64, Ubuntu 22.04 x86-64 and arm64, all 2026.4.1): `runtime/version.txt` holds `2026.4.1-22982-07f9c262b05-releases/2026/4`, the version before the first hyphen. The libraries live in `runtime/lib/arm64/Release` on macOS and `runtime/lib/intel64` or `runtime/lib/aarch64` on Linux, TBB in `runtime/3rdparty/tbb/lib`, and the versioned names are `libopenvino.2641.dylib` and `libopenvino.so.2641`, the CPU plugin `libopenvino_arm_cpu_plugin.so` on both arm64 archives and `libopenvino_intel_cpu_plugin.so` on x86-64, TBB `libtbb.12.dylib` and `libtbb.so.12`.
- Read from the vendored OpenVINO CMake (`cmake/developer_package/version.cmake`): the library version suffix is the `SOVERSION`, which is major, minor and patch joined with the leading `20` removed (`2026.4.1` gives `2641`), so the file names follow from `version.txt`. Read from `cmake/developer_package/packaging/archive.cmake`: Windows archives keep DLLs under `runtime/bin/<arch>/<build type>` and macOS under `runtime/lib/<arch>/<build type>`, Linux under `runtime/lib/<arch>`; the architecture folder is `intel64` for x86-64, `arm64` on Apple and `aarch64` on Linux arm64 (measured). Windows DLLs carry no version suffix (`ENABLE_LIBRARY_VERSIONING` is off there), so the names are `openvino.dll`, `openvino_c.dll`, `openvino_ir_frontend.dll`, `openvino_intel_cpu_plugin.dll` and `tbb12.dll` under `runtime/3rdparty/tbb/bin`; no Windows archive was unpacked here, so these names are read from the build rules and the install guide, not measured.
- Read from our code: the `anet-decide` tests build the runtime bundle by hand with the same rules (`write_runtime_source`), which this spec replaces with the shared packager so the tests verify the tool.

## Scope

In scope:

- A library function in `anet-decide` that writes the bundle directory for one of four platforms from an archive root, and an `anet-sign runtime` command that calls it and signs the result.
- Using that function in the `anet-decide` tests in place of the hand-built bundle.

Out of scope, recorded in TODO.md as goals:

- A Windows archive (none unpacked here) and a Windows run; the Windows names are checked against a synthetic archive tree only.
- GPU and NPU plugins, which no machine here can load.

## Requirements

Written in EARS form. **A platform** is one of `linux-x86_64`, `linux-aarch64`, `macos-aarch64` and `windows-x86_64`.

| ID | Requirement |
|---|---|
| PKG-1 | WHEN given an archive root and a platform, the packager SHALL read the version from `runtime/version.txt`, derive the library names from it, and copy exactly TBB, the core library, the C API library, the IR frontend and the CPU plugin into a new directory under the names the platform's loader and OpenVINO look for, following symbolic links so the files are regular. |
| PKG-2 | The packager SHALL write `plugins.xml` naming only the `CPU` device by the plugin's bare file name, and `runtime.json` with format version 1, the archive's version, `load_order` of TBB, core and C API, and `plugins_registry` `plugins.xml`. |
| PKG-3 | IF `runtime/version.txt` is missing or not a version, or any of the five files is missing from where the platform's layout puts it, THEN the packager SHALL refuse naming the path and SHALL leave no output directory. |
| PKG-4 | IF the output directory already exists, THEN the packager SHALL refuse without touching it. |
| PKG-5 | WHEN `anet-sign runtime` runs, it SHALL package the archive and sign the directory as a base `inference-runtime` bundle with the given version, so the result imports into the store and loads as the engine's runtime. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| PKG-1 | Tests build synthetic archive trees for all four platforms with the documented layouts and check the copied names; the `anet-decide` runtime tests load a bundle packaged from the real archive on macOS arm64 and Linux arm64. | 2026-11-03: `every_platform_gets_its_five_files_the_registry_and_the_descriptor` passes on macOS and Linux for all four platforms; every runtime and model test of specs/0005 (20 on macOS, 22 on Linux arm64) loads the bundle the packager wrote from the real archive. `anet-sign runtime` also packaged the Ubuntu 22 x86-64 archive on the Mac (56.8 MB CPU plugin, `libopenvino.so.2641`), which cannot be loaded here but shows the x86-64 layout is found. |
| PKG-2 | The same tests parse `plugins.xml` and `runtime.json`. | macOS and Linux: the registry names only `CPU` by the plugin's bare name; the descriptor has format version 1, version `2026.4.1`, the three-entry load order and `plugins.xml`, and parses as the engine's `RuntimeDescriptor`. |
| PKG-3 | Tests remove `version.txt`, corrupt it, remove each library in turn, and name the wrong platform, and check the refusal and that no output exists. | macOS and Linux: `missing_inputs_are_refused_without_output` and `version_is_read_from_the_archive_text` pass. On the Mac, `anet-sign runtime` on the x86-64 Linux archive with `--platform windows-x86_64` refused naming `runtime/3rdparty/tbb/bin/tbb12.dll` and left nothing. |
| PKG-4 | A test packages twice into the same directory. | macOS and Linux: `existing_output_is_refused_untouched` and the second run in `runtime_packages_and_signs_an_archive` pass. |
| PKG-5 | `runtime_packages_and_signs_an_archive` in `anet-sign` runs the command on a synthetic archive with the host's layout and verifies the envelope and manifest (role, kind, version, entry, seven files); the `anet-decide` suite imports and loads what the same packager writes from the real archive. | macOS and Linux: both pass. On the Mac, `anet-sign runtime` on the real macOS archive wrote and signed the bundle (digest `e76fd89e...`, the same files the decision tests load). |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the tests on macOS and on Linux in Docker with the archives. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for `anet-decide` and `anet-sign` on macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; `anet-decide` 25 tests on macOS and 27 on Linux arm64, `anet-sign` 5 on both. Nothing has run on Windows. |

## Design

- **`anet_decide::package`.** `Platform` is an enum parsed from the four names. `ArchiveLayout::for_platform(version)` gives the library directory, the TBB directory and the five file names. `write_runtime_bundle(archive, platform, out)` creates `out`, copies with `std::fs::copy` (which follows symbolic links), writes the registry and the descriptor, and removes `out` again on any failure. The version comes from `runtime/version.txt` up to the first hyphen and must be three dot-separated numbers.
- **`anet-sign runtime <archive> --platform <name> --out <directory> --key <signing-key.json> --version <number>`** packages, then calls `sign_bundle_directory` with role `inference-runtime`, kind `base`, entry `runtime.json`, and prints the bundle digest.
- **Tests.** The `anet-decide` test helper `write_runtime_source` is replaced by the packager, so every runtime and model test of specs/0005 also exercises the packager on the real archive.

Alternatives considered:

- **Detecting the platform from the archive.** Rejected: the archive's directory names do not distinguish Linux arm64 from Android or future layouts, and a vendor packaging for another machine must say which; the packager refuses when the named layout is not there.
- **Packaging inside `anet-sign` alone.** Rejected: the names and the descriptor are the engine's contract (specs/0005), so they live next to the loader that reads them and the engine's tests check them.

## Risks and open questions

- The Windows names come from the build rules and the install guide; a Windows archive has not been unpacked here, so a difference would show only on the Windows box.
- Intel can change the archive layout between releases; the packager refuses what it does not find rather than guessing, so a new layout fails loudly.

## Status log

- 2026-11-03: Draft written from the three unpacked archives and the vendored CMake rules; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: the platform is named, never guessed; every missing file is a refusal; the engine's own tests load what the packager writes.
- 2026-11-03: Implemented as `anet_decide::package` and `anet-sign runtime`; the decision tests now build their runtime bundle with the packager. Evidence recorded above; the spec stays Approved until a Windows archive is packaged and loaded on the Windows box; the goals are in TODO.md.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: packaging the Windows archive and loading the bundle it gives. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-08: PKG-1 replaced by specs/0024 FMT-9: the packager copies six files, the ONNX frontend beside the IR frontend, under the same naming rule per platform; PKG-2 to PKG-5 hold with six files in the manifest. The test `every_platform_gets_its_five_files_the_registry_and_the_descriptor` is now `every_platform_gets_its_six_files_the_registry_and_the_descriptor`.
- 2026-11-08: PKG-2 replaced by specs/0025 DEV-5: the registry names the devices the bundle carries (`CPU` always, `GPU` and `NPU` when `anet-sign runtime --devices` asks for them, on Linux x86-64 and Windows only) and the GPU and NPU plugin files are copied beside the six of specs/0024.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). The tests package the unpacked Windows archive with `write_runtime_bundle` and load it: `anet-decide` 44 of 44, so the Windows DLL names of the build rules load from the bundle. Still owed: `anet-sign runtime` run by hand on the archive.
- 2026-11-11: Windows run, second pass (the same machine and toolchain as the first entry of this date). `anet-sign runtime` run by hand on the Windows archive; see specs/0005's entry of this date.
