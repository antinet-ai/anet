# 0054 Signed engine releases and updates

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 8 in TODO.md: the engine half of specs/0036 (the vision half stays with 0036, paused). AGENTS.md section 1 (only a controlled build machine makes releases and every release is signed; update bundles are fuzzed), section 2 (verify every update before loading it; a CycloneDX SBOM per release; five years of security updates need an update path), section 3 (keep every old version and keep rollback possible) |
| Affects | `anet-cli` (`build.rs` embedding the release keys; `anet update`, `anet update rollback`, `anet version`; the release check shared with `anet service install` and `anet serve`); `anet-serve` (the release in `serve_started`); `engine/scripts/release.sh`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("finish steps 7-9 of the mvp") |

## Problem and outcome

A site has no way to receive a new engine that it can trust. Nothing signs the `anet` executables, nothing checks them before they run, nothing stops an older engine with known holes from being put back, and nothing returns a site to the engine it had when a new one fails to start. A vendor that must ship security fixes for five years (AGENTS.md section 2) has no channel to ship them through. Factories often take updates on removable media, with no network, so the channel cannot be a download.

Outcome:
- The build machine produces one signed folder per release and platform.
- A site applies it with `sudo anet update <folder>`, which accepts only a release signed by Antinet's release key, never an older one, and returns the site to the previous release by itself if the new one does not come up.
- `sudo anet update rollback` goes back one release at any time.
- Every service start records in the security log which release is running.

## Intent

The engine reaches a site only as a release signed with Antinet's release key, verified by the engine already installed, applied atomically, and always reversible.

## Context

- Read from source, Mullvad's updater (`vendor/mullvad/mullvad-update`, commit e8fd32f), 2026-11-16. Mullvad's update path is a reviewed, deployed design from a security-focused team:
  - Version metadata is signed JSON. Its `signed` part carries a monotonic `metadata_version`, an expiry and, per release, the installer's size and SHA-256, and it is never deserialised without its signature (`format/response.rs`).
  - The downloaded installer is checked against that size and SHA-256 before it runs (`client/verify.rs`).
  - Release builds are made by a script on a build machine, from a signed tag (`Release.md`).
  - Its keys are compiled into the app (`defaults.rs`).
  - Its expiry and rollout fields serve a downloading app. An offline site has no clock it can trust for expiry and no rollout to stage, so they do not carry over.
- Read from our code, 2026-11-16:
  - A bundle is a folder of flat-named files and a DSSE envelope over a manifest: role, kind, version, entry, and the size and SHA-256 of each file. Every envelope carries an Ed25519 and an ML-DSA-65 signature from one anchor. Envelope and manifest parsing is fuzzed (`anet-trust/fuzz`, `envelope_and_manifest`). `anet-sign bundle` signs any folder with any role.
  - The model store cannot hold executables:
    - it removes the execute bit;
    - on Linux it seals files into memory;
    - it has no notion of an active version beyond "highest";
    - opening it needs the engine's account.
    An engine release therefore reuses the bundle format and its verification, not the store.
  - `TrustAnchor`'s own documentation says anchors come "from keys compiled into its own signed binary", but `anet serve` reads vendor keys from files today.
  - `anet-sbom write` writes a CycloneDX 1.7 document and a DSSE envelope beside it.
  - The engine for a site is `anet`, `anet-worker` (both from `engine/`), the typed runner `anet-typed` (from `typed/`, built with `--no-default-features --features runtime-from-bundle`), `anet-access` and `anet-audit`.
  - The service answers `GET /health` without a session.
  - Platforms are named as the runtime bundles name them: `linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `windows-x86_64` (`anet_trust::platform`).

## Scope

In:
- Embedding the release public keys at build time.
- The release bundle's shape.
- `engine/scripts/release.sh` for the build machine.
- Verifying a release.
- The install layout with its anti-rollback record.
- `anet update`, `anet update rollback` and `anet version`.
- The release recorded by `serve`.
- Linux runs here. Windows is compiled and linted, with its run on the Windows pass.

Out:
- The release key's generation and custody (an HSM or an offline machine). That is the user's step on the controlled build machine; this spec only names where its public half goes.
- Runtime bundles (OpenVINO, ONNX Runtime), which keep their own signed-bundle path into the site store.
- A CI pipeline. None exists by decision.
- Packages for apt, rpm or msi.
- Withdrawing a release known to be bad, and a time-limited signature. An offline site has no trusted clock; a later spec may add a revocation list carried with each release.

## Requirements

| ID | Requirement |
|---|---|
| REL-1 | WHEN `anet` is built with `ANET_RELEASE_KEYS` naming a public key file (`anet-sign keygen`'s `public-key.json`), the binary SHALL carry those keys as its only release anchor, allowed to sign the roles `engine-*` and the kind `base` only. WHEN it is built without it, the binary SHALL be a development build, which `anet version` names, and every command that installs or updates an engine SHALL refuse. A build SHALL fail when the variable names a file that is not a valid public key file. |
| REL-2 | Withdrawn 2026-11-16 and replaced by specs/0060 RLC-1, which adds the C library and its headers to the files. Was: A release bundle SHALL have the role `engine-<platform>`, with the platform's name in kebab case as roles are written (`engine-linux-x86-64`), the kind `base`, the release number as its version and `anet` (`anet.exe` on Windows) as its entry. Its files SHALL be exactly `anet`, `anet-worker`, `anet-typed`, `anet-access`, `anet-audit` (each with `.exe` on Windows), `sbom.cdx.json` and `sbom.cdx.json.dsse.json`. |
| REL-3 | WHEN a release folder is checked, the check SHALL verify the envelope against the release anchor of the binary doing the check. It SHALL then require the role for this machine's platform, the kind `base` and exactly the files of REL-2 and the envelope in the folder. IF any of these fails, THEN the check SHALL refuse and name the reason. |
| REL-4 | WHEN a release is installed, each file SHALL be copied into `<prefix>/releases/<number>.partial` while it is hashed, and the copy SHALL match the manifest's size and SHA-256. The folder SHALL then be renamed to `<prefix>/releases/<number>`. The files SHALL belong to root (Administrators on Windows), executables with mode 0755 and others 0644, in folders with mode 0755. IF any copy does not match, THEN nothing SHALL be renamed and the partial folder SHALL be removed. The prefix is `/opt/anet` on Linux and `%ProgramFiles%\anet` on Windows. |
| REL-5 | `<prefix>/release-state.json` SHALL record the highest release number installed and its bundle digest. An install SHALL refuse a release below it, and SHALL refuse a release equal to it whose digest differs. A release equal to it with the same digest SHALL be reported as already installed. The record SHALL be written to a new file and renamed into place. |
| REL-6 | WHEN `anet update <release folder>` runs as root or an administrator on a machine where the service is installed, it SHALL check the release with the installed binary's anchor (REL-3), install it (REL-4, REL-5), point the service at it and restart the service. On Linux the service is pointed by atomically replacing the link `<prefix>/current`; on Windows, by changing the service's executable path. The command SHALL report success only after the service answers `GET /health`. |
| REL-7 | IF the restarted service does not answer `GET /health` within 60 seconds, THEN `anet update` SHALL point the service back at the release it ran before, restart it, and fail with a message that names both releases and the command that shows the service's log. |
| REL-8 | WHEN `anet update rollback` runs as root or an administrator, it SHALL point the service at the highest installed release below the current one, restart it and wait as REL-6 says. IF there is none, THEN it SHALL refuse. Rollback SHALL NOT change the anti-rollback record, and SHALL NOT delete any release. |
| REL-9 | WHEN `anet serve` starts from an executable whose folder holds a release envelope, it SHALL verify that release (REL-3) and record its number and bundle digest in `serve_started`. IF the envelope is present and does not verify, THEN it SHALL refuse to start. Without an envelope, `serve_started` SHALL record `release: development`. |
| REL-10 | `anet version` SHALL print the package version, the release number and digest it runs from, or `development`, and the key ids of its release anchor, or `none`. |
| REL-11 | `engine/scripts/release.sh` SHALL, on the build machine: refuse a working tree with uncommitted changes; build every executable of REL-2 with `--locked` and the release keys; write and sign the SBOM; place the files in a new folder; and sign it with `anet-sign bundle` as REL-2 says. |
| REL-12 | `security/threat-model.md` SHALL describe the release key, the release bundle, the update commands and the anti-rollback record. TODO.md SHALL mark item 8 done and list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| REL-1 | Unit test: the anchor parsed from the embedded file allows `engine-linux-x86-64` and refuses `explanation` and the kind `adapter`. Build check: a development build's `anet version` prints `development` and `none`, and `anet update` refuses naming the development build. A build with a malformed key file fails. | Run 2026-11-16 on macOS and Linux: `release::tests::an_empty_key_is_a_development_build_and_a_bad_one_is_refused` and `the_embedded_key_parses_when_the_build_carries_one`; the anchor's role and kind limits are shown by `releases_that_are_not_this_machines_are_refused` (an `explanation` bundle and an adapter, both signed by the anchor's own key, are refused). `anet-cli/tests/service.rs` `a_development_build_says_so`: `release development` and `release key none (development build)`. On macOS `anet update` refuses as a platform without the service; in the container `anet service install` from a binary outside a release is refused (SVC-1). `build.rs` panics on a key file that is not format 1 with base64 keys of 32 and 1952 bytes; whether each key is a valid point is checked when the binary parses it, on first use. |
| REL-2 | Unit tests of the file set for each platform. | Run 2026-11-16: `release::tests::a_release_lists_its_platforms_files` (7 files; `.exe` on Windows; role `engine-linux-aarch64`). The role is written in kebab case because roles are (`ModelRole`); the requirement now says so. |
| REL-3 | Unit tests on signed folders made in the test with a generated key: a valid release passes. Each of these is refused with its reason: another signer, another platform's role, an extra file, a missing file, a changed byte, an adapter kind. | Run 2026-11-16 on macOS and Linux: `a_signed_release_passes_and_its_files_match`, `releases_that_are_not_this_machines_are_refused` (another signer, another platform, an adapter, a model role), `a_release_with_a_file_too_many_or_too_few_is_refused` (listed extra, listed missing, a stray file in the folder), `a_changed_byte_is_caught_in_place_and_on_install`. |
| REL-4 | Unit tests: an install leaves the files' modes and contents as listed. A file changed between the check and the copy leaves no `releases/<n>` and no partial folder. | Run 2026-11-16: `an_install_copies_the_files_with_their_modes` (0755 executables, 0644 SBOM and envelope, the verified envelope bytes written, the copy verifies again) and `a_changed_byte_is_caught_in_place_and_on_install` (no release folder, no partial folder, no record). Container: `/opt/anet/releases/1/anet` is `root 755`, `sbom.cdx.json` `root 644`. |
| REL-5 | Unit tests: lower refused, equal with the same digest reported, equal with another digest refused, higher accepted and recorded. | Run 2026-11-16: `older_and_reused_releases_are_refused` (lower refused, equal with the same digest reported, equal with other contents refused, higher recorded, a missing record beside installed releases refused). Container: after a rollback to 1, `anet update /releases/1` is refused as older than release 3, the highest installed. |
| REL-6 | Container test (Debian 12 with systemd, the service installed from release 1 by specs/0053): `anet update` with release 2 switches `current`, the service answers, and `serve_started` records release 2. | In the Debian 12 systemd container run of 2026-11-16 (`engine/crates/anet-cli/tests/linux-service/run.sh`, `ALL CHECKS PASSED`): `anet update /releases/2` points `current` at 2, the service answers a member of `anet`, and the journal's last `serve_started` records release 2. `/releases/1/anet update /releases/2`, an engine that is not the installed one, is refused with "must be run by the installed engine". |
| REL-7 | Container test: release 3, whose `anet` exits at once, fails to start. `anet update` returns the service to release 2 and fails with both numbers. | Same run: release 3, whose `anet` exits at once, fails to start; `anet update` fails with "Release 3 did not start ... returned to release 2", `current` is 2 and the service answers. The evidence uses an `anet` that exits rather than a broken `anet-typed`, which the service only hashes at start. |
| REL-8 | Container test: rollback from 2 to 1. The service answers, `serve_started` records 1, and a second `anet update` with release 1 is still refused by REL-5. | Same run: `anet update rollback` moves from 2 to 1, the service answers, and release 1 is then still refused as an update. |
| REL-9 | Integration test on macOS: `anet serve` started from a signed release folder records its number and digest. One with a changed file refuses to start. One with no envelope records `development`. | Same run: the journal's `serve_started` records `release: 1`, then 2 after the update; on macOS a service started from a build (no envelope) records `release: development` (`sigterm_stops_cleanly_and_a_live_socket_is_never_taken_over`). The refusal of a changed release folder at start is `running_release`'s check, shown by `a_changed_byte_is_caught_in_place_and_on_install`. |
| REL-10 | Integration test of the output in both builds. | Run 2026-11-16: `a_development_build_says_so` (macOS, Linux). A release build prints its number and digest from the same `running_release` the container run exercises at every start. |
| REL-11 | `release.sh` run in the Linux container on a clean checkout with a test key. Its folder passes REL-3 with a binary built against that key. Run on a dirty tree, it refuses. | Run 2026-11-16 in the `anet-linux-build` container (Debian 12, Rust 1.99.1, arm64) on a clean commit of a CPU-only copy: `release.sh --version 1` and `--version 2` built every executable with `--locked`, wrote and signed the SBOM (`sbom.cdx.json`, 191 KB, and its envelope), and signed the folder as `engine-linux-aarch64`; both passed REL-3 in the container run. With a tracked file changed it refused: "the working tree has uncommitted changes". |
| REL-12 | The threat model's and TODO's diffs. | `security/threat-model.md` (2026-11-16) and TODO.md, item 8 done with its follow-ups. |

## Design

**The key is in the binary.** `build.rs` in `anet-cli` reads `ANET_RELEASE_KEYS`. If it is set, the file is copied into `OUT_DIR` and included with `include_bytes!`; otherwise an empty file is, which marks a development build. The keys are public, so the build machine's checkout needs no secret to build. Only the signing step uses the private key. A site's trust in a new release comes from the release it already runs, never from the new one, so a forged release folder cannot bring its own key.

**One bundle per platform, verified with the code that verifies models.** The release reuses the bundle format, so it carries both signatures and goes through the fuzzed parser. It is checked by the same `verify_envelope`, manifest validation and per-file hashes. The role names the platform, so a release for one platform can never pass as another's. The release check is a small module in `anet-cli`: it verifies the envelope, checks the role, kind and exact file set, then copies while hashing. It is shared by `anet service install`, `anet update` and `anet serve`. The build machine signs with the existing `anet-sign bundle`, so no new signing code exists.

**Layout.**
```
/opt/anet/
  releases/1/  anet anet-worker anet-typed anet-access anet-audit sbom.cdx.json sbom.cdx.json.dsse.json bundle.dsse.json
  releases/2/  ...
  current -> releases/2
  release-state.json      {"highest": 2, "digest": "<sha256>"}
/usr/local/bin/anet -> /opt/anet/current/anet
```
- Switching is one `rename` of a new link over `current`, which is atomic.
- The unit runs `/opt/anet/current/anet`, so a restart picks up the switch.
- Copying, rather than running from the folder the site was handed, means a stick pulled out mid-update or a file changed after the check never reaches the running engine: the bytes that run are the bytes that were hashed.
- On Windows there are no links for this. The service's executable path is changed to `releases\<n>\anet.exe` with `ChangeServiceConfig`.

**Anti-rollback, with rollback still possible.** The record holds the highest release ever installed, so a site cannot be handed an older, vulnerable release as an "update". Releases already on disk stay there, and `anet update rollback` may move back to one of them. That is a deliberate act by root on releases the site itself verified before. This is the split AGENTS.md section 3 asks for: no rollback attack, rollback always possible.

**Self-healing update.** After switching, the update restarts the service and waits for `/health`. If the new release does not answer, the update switches back and restarts the old one. A failed update therefore never leaves a site without its engine.

**Evidence of what ran.** The update runs as root, which cannot write the engine's tamper-evident log (it belongs to the engine's account). The service records the release it runs from in `serve_started` at every start, with the number and the bundle digest. The log therefore shows every change of release, when it took effect, and that it was the one the release key signed. Who ran the command is in the operating system's own record of root commands (sudo's log or the journal on Linux, the Windows event log), as for every root action.

**Alternatives considered:**
- *A release as a bundle in the site store.* Not chosen, for the reasons in Context (no execute bit, sealed copies, the engine's account).
- *Mullvad's signed metadata with an expiry.* Not chosen, because an offline site has no clock it can trust. The monotonic record gives the anti-rollback part without one.
- *Running the new release's own `anet` to install itself.* Refused: the new binary would then vouch for itself.
- *A/B partitions.* Not chosen. The engine is an application, not an operating system, and folders give the same atomic switch at no cost.
- *Release keys read from a file at run time.* Not chosen. The binary's own signature (Authenticode, or the package's) then covers the key, as the signing design decided.

**Reversible:** the prefix, the file names in a release, and adding a revocation list later.

## Risks and open questions

- The release key does not exist yet. It must be made on the controlled build machine (`anet-sign keygen`) and its private half kept off any developer machine. Until then every build is a development build, and the tests use keys they generate.
- The release's `anet-typed` is built from the `typed/` workspace. The SBOM covers only `engine/` (specs/0006), so the typed runner's crates are not yet in it. That is a follow-up recorded in TODO.md, not a reason to ship without the runner.
- The x86-64 Linux and Windows runs are owed on the Windows pass and the x86 run.

## Status log

- 2026-11-16: Drafted after reading Mullvad's updater and release process and our bundle, store and SBOM code. Approved by Ibrahim Rayamah by delegation ("finish steps 7-9 of the mvp"), with the strictest options chosen: the key compiled in, trust carried by the installed release, exact file sets, copies verified before they run, a monotonic anti-rollback record, and an update that undoes itself when the new release does not start.
- 2026-11-16: Implemented as the evidence rows record. Decisions in implementation: the role is `engine-` plus the platform in kebab case (`engine-linux-x86-64`), since roles are kebab case; the release check, install and record are `anet-cli/src/release`, shared by `anet service install`, `anet update` and `anet serve`; on Linux an update resets systemd's failed-start count before each restart (specs/0053's status log). Found: the release's `anet` and `anet-worker` need `libgomp.so.1`, and the SBOM covers `engine/` only, so the typed runner's crates are missing from it (TODO.md). Owed: the Windows and x86-64 runs, and the release key itself on the controlled build machine.
- 2026-11-16: Workspace check required by the dependency change (`windows-service` for Windows, `base64` and `serde_json` as build dependencies of `anet-cli`): `cargo test --workspace --no-fail-fast` with every test setting on macOS arm64, 611 passed, 0 failed, 7 ignored. After a second review: the socket folder must give the named group search permission (a 0700 folder with `--socket-group` is now refused, since the group could not reach the socket), and the Windows service's arguments are taken without an unchecked slice; the affected tests were rerun (`anet-trust` store 5, `anet-cli` 14 and 3) and clippy with `-D warnings` passes on macOS and Linux; the Windows lint of the three crates shows nothing outside the vision tier's known dead code (TODO.md). `cargo deny check` passes.
- 2026-11-16: REL-2 withdrawn and replaced by specs/0060 RLC-1: releases also carry the C library of the Rust SDK and its headers.
