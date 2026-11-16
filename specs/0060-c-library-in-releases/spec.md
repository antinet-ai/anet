# 0060 The C library in the signed release

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The follow-up of specs/0059: vendors get the C library and its headers from the signed engine release, not by building from source. Replaces specs/0054 REL-2 with RLC-1 |
| Affects | `anet-cli/src/release` (the file list and the install modes); `engine/scripts/release.sh`; `anet-cli/tests/linux-service` (the end-to-end check and its image); `specs/0054` (REL-2 marked withdrawn); `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("ship the c library in the signed release, no one is building from source for now") |

## Problem and outcome

The first customer builds in C++. specs/0059 gave them a C library and a C++ header, but only as Rust source, so their engineers would need a Rust toolchain and our repository to get a library. The library they link would then not be one that we signed, that the SBOM lists, or that `anet update` replaces.

Outcome: the signed release carries the library and both headers, verified with every other file. On an installed machine they live at `/opt/anet/current` (the release folder on Windows), so a vendor builds and links against one stable path:

```bash
g++ -std=c++17 -I/opt/anet/current app.cpp -L/opt/anet/current -lanet_client -Wl,-rpath,/opt/anet/current
```

## Intent

The engine release ships the C library of the Rust SDK and its two headers, signed, verified and installed like every other file of the release.

## Context

- **Read from source, `anet-cli/src/release/mod.rs` (specs/0054), 2026-11-16.**
  - `release_files` is exactly the five executables and the SBOM pair (REL-2).
  - `check_release` refuses a folder that holds anything else, or anything that is not a regular file, so a release is flat.
  - `install_release` copies each listed file while hashing it, at mode 0755 for the executables and 0644 for the rest.
  - `/opt/anet/current` points at the installed release.
- **Read from source, `engine/scripts/release.sh`.** It builds with `--locked` and the release keys, writes the SBOM, and signs the folder with `anet-sign bundle`.
- **Read from source, `anet-sbom/src/graph.rs`.** The SBOM starts from every workspace member not marked `release = false`. `anet-client` and `anet-client-c` are such members, so the SBOM already lists them and what they use.
- **Cargo's `cdylib` outputs**, cited from the Cargo and rustc reference:
  - `libanet_client.so` on Linux;
  - `libanet_client.dylib` on macOS;
  - `anet_client.dll` with the import library `anet_client.dll.lib` on Windows, which MSVC links against.
- **Measured, 2026-11-16.** The library exports the 18 functions the header declares (specs/0059 CPP-2).

## Scope

In:
- The platform's library files and `anet_client.h` and `anet_client.hpp` in every release, signed with it.
- Installed at mode 0644 with the release.
- Checked end to end on Linux: a vendor account builds a C++ program against the installed release and reaches the installed service through it.

Out:
- Copying the library into system folders such as `/usr/local/lib`. The release folder is the one place, so an update or rollback switches the library with the engine.
- A pkg-config or CMake package description, which can come when a second vendor asks.

## Requirements

| ID | Requirement |
|---|---|
| RLC-1 | A release bundle SHALL be as specs/0054 REL-2 says, except that its files SHALL be exactly:<ul><li>`anet`, `anet-worker`, `anet-typed`, `anet-access` and `anet-audit`, each with `.exe` on Windows;</li><li>`sbom.cdx.json` and `sbom.cdx.json.dsse.json`;</li><li>`anet_client.h` and `anet_client.hpp`;</li><li>the platform's C library: `libanet_client.so` on Linux, `libanet_client.dylib` on macOS, and `anet_client.dll` with `anet_client.dll.lib` on Windows.</li></ul>REL-3's check SHALL require exactly these. |
| RLC-2 | `engine/scripts/release.sh` SHALL build `anet-client-c` with the other crates, `--locked` and in release mode, and SHALL place its library files and the two headers from `sdk/cpp/include` in the release before signing it. |
| RLC-3 | An install SHALL copy the library and the headers with the release at mode 0644, so that `/opt/anet/current` holds them once a release is installed, and an update or rollback switches them with the engine. |
| RLC-4 | WHEN a release is installed on Linux, a program built by a vendor account against `/opt/anet/current` with `-Wall -Wextra -Werror` SHALL reach the installed service through the library: log a person in and read the status. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| RLC-1 | Unit tests in `release/tests.rs`: the Linux and Windows file lists; a release missing the library, or holding a stray file, is refused. | Run 2026-11-16 on macOS arm64: `a_release_lists_its_platforms_files` (Linux 10 files with `libanet_client.so` and both headers; Windows 11 with `anet_client.dll` and `anet_client.dll.lib`; macOS `libanet_client.dylib`) and `a_release_with_a_file_too_many_or_too_few_is_refused` (a release missing the library is refused, as is a stray file); all 9 release tests pass. The SBOM of the Linux release lists `anet-client-c` (checked by `run.sh`). |
| RLC-2 | A Linux release built by `release.sh` in the build image holds the files, and `check_release` accepts it during install. | Run 2026-11-16: `release.sh` built and signed releases 1 and 2 for linux-aarch64 in the build image from a clean committed copy (commit 104a932); each holds the five executables, the SBOM pair, `libanet_client.so` (2.5 MB) and both headers, and `anet service install` and `anet update` accepted them. |
| RLC-3 | `run.sh`: the modes and owner of the library and headers under `/opt/anet/releases/1`, and the files reached through `/opt/anet/current`. | Run 2026-11-16 in the Debian 12 systemd container: `run.sh` found the library and both headers root-owned at 0644 under `/opt/anet/releases/1` and reached them through `/opt/anet/current`; update, revert and rollback switched them with the engine (REL-6 to REL-8 pass). |
| RLC-4 | `run.sh`: as the vendor account, `g++` builds `client.cpp` against `/opt/anet/current`, and the program logs the administrator in and reads the status. | Run 2026-11-16 in the same container: as the account `vendor` in the group `anet`, `g++ -std=c++17 -Wall -Wextra -Werror -I/opt/anet/current client.cpp -L/opt/anet/current -lanet_client -Wl,-rpath,/opt/anet/current` built the program, which logged the administrator in and read the status through the library. The run ended with ALL CHECKS PASSED. |

## Design

The release folder stays flat, as REL-3 requires: the library and the headers sit beside the executables. The vendor therefore has one path for the compiler and the linker, and one for the run-time search path. The release is signed as a whole, so the library is covered by the same envelope, file digests, anti-rollback record and SBOM as the engine it talks to. The library and the headers are not executables, so they install at 0644.

**Alternatives considered:**
- *A separate SDK bundle with its own role.* Not chosen. It would mean a second artefact to sign, version and keep in step with the engine. The library must match the service it talks to, which is exactly what one release gives.
- *Linking the library into `/usr/local/lib`.* Not chosen, for the reason under Scope Out.

## Risks and open questions

- The Windows release carries `anet_client.dll` and its import library, but neither has been built or linked on Windows. That run is owed with the other Windows checks.

## Status log

- 2026-11-16: Written after the instruction to ship the library in the signed release. Approved by Ibrahim Rayamah by delegation, as the header records.
- 2026-11-16: Implemented as the evidence rows record. Owed: the Windows release, with the DLL and its import library built and linked by MSVC.
