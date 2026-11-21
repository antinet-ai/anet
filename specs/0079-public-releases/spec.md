# 0079 Public preview releases

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md follow-ups of specs/0054 (make the release key on the controlled build machine), 0055 (publish the Python wheel with each release), 0056 and 0057 (publish to npm and NuGet with each release) and 0006 (run `anet-sbom` on the controlled build machine). AGENTS.md section 1 (only a controlled build machine makes releases and every release is signed; evidence is kept) and section 2 (a CycloneDX SBOM per release; five years of security updates need an update path) |
| Affects | `.github/workflows/release.yml` (new) in `antinet-ai/antinet`; the new public repository `antinet-ai/anet` (release pages, `install.sh`, `README.md`); `engine/scripts/release.sh` (an archive and its checksum beside the folder); `sdk/python/pyproject.toml`, `sdk/dotnet/Anet/Anet.csproj`, `engine/crates/anet-client/Cargo.toml` (published names and versions); `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-21 |

## Problem and outcome

Nobody outside this repository can run anet today. The repository is private, nothing is on crates.io, PyPI, npm or NuGet, and a signed release exists only as a folder `release.sh` leaves on a developer's disk. A site that wants to try Antinet on its own, a vendor that wants to embed it, and roomnet (built on anet) all stop at the first step. An outsider who clones roomnet gets an authentication error from `uv sync` and `cargo build`, because both reach into the private repository.

Outcome:
- Anyone can install a signed anet preview on Linux (x86-64, arm64) or macOS (arm64) with one command, from a public page, without access to the source.
- Before running anything, they can check that the archive is the one Antinet's release workflow built, and an air-gapped site can make the same check on a connected machine before carrying the archive in.
- `pip install antinet`, `npm install antinet`, `dotnet add package Antinet` and `cargo add anet-client` fetch the SDKs, at the version that matches the release.
- Every release has its SBOM, its build provenance and its source commit on the public page.

## Intent

Antinet's release workflow builds, signs and publishes each preview release of the engine and its SDKs to a public repository and to the public registries, with build provenance that anyone can check, on a connected machine or offline.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-21:**
  - Releases go to a new public repository, `antinet-ai/anet`, that holds only release pages, the install script and its README. The source stays private.
  - GitHub Actions is the controlled build machine. The release signing key sits in a protected environment that runs only after he approves each release.
  - The SDKs publish as `antinet` on PyPI and `Antinet` on NuGet (imports stay `anet`), `anet` on npm and `anet-client` on crates.io.
  - The first releases are previews, published now on the platforms already verified, with the gates of TODO.md ("Release gates") owed for 1.0.
- **Measured 2026-11-21:** PyPI `anet` and NuGet `Anet` belong to other people; PyPI `antinet`, npm `anet`, crates.io `anet` and `anet-client` are free. The organisation's only public repository is `.github`.
- **Read from source, 2026-11-21:**
  - `engine/scripts/release.sh` (specs/0054, 0060, 0036) builds and signs one release folder for the machine it runs on, for `linux-x86_64`, `linux-aarch64`, `macos-aarch64` and `windows-x86_64`, refuses a dirty tree, and needs `--key` (the key folder of `anet-sign keygen`) and `--repository`.
  - `anet-explain` builds llama.cpp with OpenMP, so the Linux release needs `libgomp.so.1` (specs/0054 status log).
  - `anet service install` and `anet update` exist on Linux and Windows only. On macOS, `anet serve` verifies the release folder it starts from (REL-9) and runs in the foreground.
  - `anet-client` depends only on crates.io crates and is marked `publish = false`. The Python, Node and .NET SDKs are pure in their languages and talk to the service over its socket or pipe.
  - The organisation already runs workflows for the vision tier (`.github/workflows/vision-*.yml`).
- **Cited:** GitHub artifact attestations (`actions/attest-build-provenance`) sign SLSA build provenance with Sigstore, and `gh attestation verify <file> --repo <owner/repo>` checks it; `gh attestation download` saves the bundle so the check can later run with `--bundle` and a trusted root fetched in advance (`gh attestation trusted-root`), which is how an air-gapped site checks it. PyPI, npm, crates.io and NuGet each accept trusted publishing from a GitHub Actions workflow over OIDC, with no long-lived token. GitHub hosts `ubuntu-24.04`, `ubuntu-24.04-arm` and `macos-15` (arm64) runners.

## Scope

In:
- The release workflow in `antinet-ai/antinet`, its protected environment and the release key's place in it.
- The archive per platform, its checksum file and its build provenance.
- The public repository's release page, `install.sh` and README.
- Publishing the four SDKs at the release's version.
- The preview's platforms: `linux-x86_64`, `linux-aarch64`, `macos-aarch64`.

Out:
- `windows-x86_64` releases, added when the Windows pass of specs/0053 and 0054 has run (TODO.md).
- The vision tier in public releases (`release.sh --vision`), which waits for 0044 and its build images in the registry.
- Runtime bundles (OpenVINO, ONNX Runtime) and models. A self-serve site signs them with its own vendor key, as `examples/home-site/setup-site.sh` does; shipping signed ones is its own spec.
- A way to withdraw a bad release (specs/0054, out).
- The gates of TODO.md "Release gates", owed for 1.0.

## Requirements

| ID | Requirement |
|---|---|
| PUB-1 | Withdrawn 2026-11-21 and replaced by PUB-13: built directly on `ubuntu-24.04`, a Linux release needs glibc 2.39 and does not start on Ubuntu 22.04, Debian 12 or RHEL 8 and 9. Was: WHEN a tag `release-<n>` (a positive whole number) is pushed to `antinet-ai/antinet`, the workflow `release.yml` SHALL run `engine/scripts/release.sh --version <n>` from that tag's commit on one native runner per preview platform (`ubuntu-24.04` for `linux-x86_64`, `ubuntu-24.04-arm` for `linux-aarch64`, `macos-15` for `macos-aarch64`), with `--repository https://github.com/antinet-ai/anet`. |
| PUB-2 | Withdrawn 2026-11-21 and replaced by PUB-14: GitHub allows required reviewers on a private repository's environment only on Enterprise, and `antinet-ai` is on Team. Was: The platform jobs SHALL run in the GitHub environment `release`, which SHALL require Ibrahim Rayamah's approval and accept only `release-*` tags. The release signing key SHALL exist only as that environment's secret and be written to a file under the runner's temporary folder, readable by the job's user only, for the run of `release.sh`, and removed when the job ends. The workflow SHALL use no other secret on those jobs, and SHALL pin every third-party action by commit. |
| PUB-3 | `release.sh` SHALL, beside the release folder, write `anet-<n>-<platform>.tar.gz` holding that folder as `anet-<n>-<platform>/` with every file's mode kept, and `anet-<n>-<platform>.tar.gz.sha256` in the `sha256sum` format. |
| PUB-4 | Withdrawn 2026-11-21 and replaced by PUB-16: GitHub stores attestations for a private repository only on Enterprise Cloud ("Feature not available for the antinet-ai organization", run 44895044460). Was: Each platform job SHALL attest the build provenance of its archive with `actions/attest-build-provenance`, and SHALL check its own archive with `gh attestation verify` before it uploads it. |
| PUB-5 | WHEN every platform job has succeeded, a publish job SHALL create the release `anet <n> (preview)` in `antinet-ai/anet`, marked as a prerelease, with the three archives, their checksum files, a `SHA256SUMS` file covering all three, each archive's attestation bundle, `install.sh`, and notes that name the source commit, the release key ids and the command that checks an archive. IF any platform job failed, THEN nothing SHALL be published. |
| PUB-6 | Withdrawn 2026-11-21 and replaced by PUB-17: its provenance check used `gh attestation verify`, which needs the attestations PUB-4 could not store. Was: `install.sh` SHALL detect the platform, download the archive and its checksum from the release page (the latest preview, or the release named by `--release <n>`), check the SHA-256, and check the provenance with `gh attestation verify --repo antinet-ai/antinet`. IF `gh` is not installed, THEN it SHALL refuse and print the command to check the archive by hand, unless run with `--no-provenance`, which it SHALL name in its output as an unchecked install. WITH `--archive <file> --bundle <file>`, it SHALL install from local files, for sites with no network, checking the provenance with `gh attestation verify --bundle` and a trusted root saved beside them. |
| PUB-7 | After unpacking, `install.sh` SHALL compare the key ids that the unpacked `anet version` prints with the release key ids written into `install.sh` itself. IF they differ, THEN it SHALL remove what it unpacked and refuse. |
| PUB-8 | Withdrawn 2026-11-21 and replaced by PUB-12: the macOS folder it named is the default site home, and the Linux engine needs `libvulkan.so.1` too. Was: WHERE the platform is Linux, `install.sh` SHALL refuse when `libgomp.so.1` is not found, then run `sudo ./anet service install`; WHERE the platform is macOS, it SHALL unpack into `~/.anet/releases/<n>`. |
| PUB-9 | Withdrawn 2026-11-21 and replaced by PUB-15: npm refuses the name `anet` as too similar to existing packages. Was: WHEN the release is published, a job SHALL publish the SDKs at version `0.<n>.0` from the same commit, each by trusted publishing from the environment `release` with no stored registry token: `antinet` to PyPI (import name `anet`), `anet` to npm with provenance, `Antinet` to NuGet, and `anet-client` to crates.io. IF a version is already on a registry, THEN that registry's step SHALL fail rather than overwrite it. |
| PUB-10 | The README of `antinet-ai/anet` SHALL say that the releases are previews, list the release key ids, give the install command for each platform, the command that checks an archive by hand, the offline install, and the SDK install commands. It SHALL hold no source code. |
| PUB-11 | `security/threat-model.md` SHALL describe the release workflow, the environment and its key, the public repository, `install.sh`, the registries and what each check does and does not prove. TODO.md SHALL record the release key's creation, the registry accounts and what this spec leaves out. |
| PUB-12 | WHERE the platform is Linux, `install.sh` SHALL refuse when `libgomp.so.1` or `libvulkan.so.1` is not found and name the packages that provide them on Debian, Ubuntu, Fedora and RHEL. It SHALL then run `anet update` with the installed engine (`/opt/anet/current/anet`) when one is installed, and otherwise `anet service install` from the unpacked release, as root (specs/0053, 0054). WHERE the platform is macOS, it SHALL move the release into `~/.local/share/anet/releases/<n>`, refuse when that folder exists, point `~/.local/share/anet/current` at it by a rename, link `~/.local/bin/anet` to `~/.local/share/anet/current/anet`, and print how to run `anet setup` and `anet serve`. |
| PUB-13 | WHEN a tag `release-<n>` (a positive whole number) is pushed to `antinet-ai/antinet`, the workflow `release.yml` SHALL run `engine/scripts/release.sh --version <n> --repository https://github.com/antinet-ai/anet` from that tag's commit once per preview platform: for `macos-aarch64` on `macos-15`; for `linux-x86_64` and `linux-aarch64` on `ubuntu-24.04` and `ubuntu-24.04-arm` inside the image of `release/linux-build/Dockerfile`, built on a `manylinux_2_34` base (AlmaLinux 9, glibc 2.34) pinned by digest. The Linux job SHALL refuse a release whose executables or library need a glibc symbol version above 2.34, and SHALL run the release's `anet version` inside that image before anything is attested. |
| PUB-14 | The jobs that build, sign or publish SHALL run in the GitHub environment `release`, which SHALL accept only `release-*` tags. A tag ruleset on `antinet-ai/antinet` SHALL let only repository administrators create, move or delete `release-*` tags, so pushing the tag is the approval. The release signing key SHALL exist only as that environment's secret and in one offline backup in Ibrahim Rayamah's custody; in a job it SHALL be written to a file under the runner's temporary folder, readable by the job's user only, for the run of `release.sh`, and removed when the job ends. The workflow SHALL use no other secret on the build jobs, and SHALL pin every third-party action by commit. |
| PUB-15 | WHEN the release is published, a job SHALL publish the SDKs at version `0.<n>.0` from the same commit, each by trusted publishing from the environment `release` with no stored registry token: `antinet` to PyPI (import name `anet`), `antinet` to npm with provenance (imported as `antinet`), `Antinet` to NuGet, and `anet-client` to crates.io. IF a version is already on a registry, THEN that registry's step SHALL fail rather than overwrite it. |
| PUB-16 | Each platform job SHALL sign its archive with Sigstore keyless signing (`cosign sign-blob`, cosign v3.1.4) under the workflow's own OIDC identity, writing the bundle as `<archive>.sigstore.json`, and SHALL check that bundle with `cosign verify-blob` against the certificate identity `https://github.com/antinet-ai/antinet/.github/workflows/release.yml@refs/tags/release-<n>` and the issuer `https://token.actions.githubusercontent.com` before it uploads anything. |
| PUB-17 | `install.sh` SHALL detect the platform, download the archive, its checksum and its Sigstore bundle from the release page (the latest preview, or the release named by `--release <n>`), check the SHA-256, and check the signature with `cosign verify-blob` against the identity and issuer of PUB-16 for that release's own tag. IF `cosign` is not installed, THEN it SHALL refuse and print the command to check the archive by hand, unless run with `--no-provenance`, which it SHALL name in its output as an unchecked install. WITH `--archive <file> --bundle <file> --trusted-root <file>`, it SHALL install from local files, for sites with no network, checking the signature against Sigstore's trusted root saved beside them. It SHALL refuse an archive that holds anything other than its one `anet-<n>-<platform>/` folder, or a path outside it, before unpacking. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PUB-1 | Withdrawn; see PUB-13. |
| PUB-13 | The image built here on arm64 and `release.sh` run in it with a test key: the release's highest glibc symbol version is 2.34 or lower, and `anet version` in the image prints the release. The x86-64 image and the three-platform run on GitHub are owed until the first tag. | Run 2026-11-21 on this Mac (arm64, Docker): the image from `release/linux-build/Dockerfile` on `manylinux_2_34_aarch64` (AlmaLinux 9.8, glibc 2.34) built; `release.sh --version 1` from a clean clone of `d38cb07` with a test key wrote `anet-1-linux-aarch64.tar.gz` (54.2 MB); `check-glibc.sh` found glibc 2.34 as the highest version needed by `anet`, `anet-worker`, `anet-access`, `anet-audit`, `anet-typed`, `anet-host-helper` and `libanet_client.so`, and `anet version` in the image printed `release 1 (cb4a9ef9…)`. Found on the way: the glibc 2.28 image could not build the pinned llama.cpp (status log). The x86-64 image and the run on GitHub are owed until the first tag. |
| PUB-2 | Withdrawn; see PUB-14. |
| PUB-14 | The environment's settings (tag rule) and the ruleset read back with `gh api`; the workflow file's action references are all 40-character commits (a check in the workflow's own lint step); a job's log shows no key material. | Set 2026-11-21: environment `release` with the custom deployment policy `release-*` (type tag); ruleset 27774997 "release tags" (active; creation, update and deletion of `refs/tags/release-*` restricted; bypass: the repository admin role); `RELEASE_SIGNING_KEY` set in the environment; `release/public-key.json` committed (71edb19). The repository's only administrator is Ibrahim Rayamah; one other member has read access. The job log check is owed with the first run. |
| PUB-3 | Unit check in `release.sh`'s test: the archive unpacks to the folder, every file's mode is kept, the folder passes REL-3, and `sha256sum -c` passes. | Run 2026-11-21: `engine/scripts/test-release-archive.sh` passes on macOS and in Debian 12 (bytes and modes kept, one `<name>/` folder, checksum passes, a second run and an unsigned folder refused, a changed archive fails its checksum). `release.sh --version 1` with a test key on this Mac wrote `anet-1-macos-aarch64.tar.gz` (29.9 MB) and its `.sha256`; the unpacked `anet version` printed `release 1 (7f43c78a…)` and the test key, which is REL-3 passing on the archived folder. |
| PUB-4 | Withdrawn; see PUB-16. |
| PUB-16 | The workflow's own check step passes on each platform; the same check on a changed file fails. | Run 2026-11-21 on this Mac with cosign v3.1.4 on cosign's own keyless-signed release (`cosign-darwin-arm64` and its `.sigstore.json`): the wrong identity is refused, the right one verifies online and again with the network cut and a saved `trusted_root.json`, and a changed file fails its signature. The workflow run is owed. |
| PUB-5 | The dry run publishes a prerelease to a test public repository with every listed file; a run with one platform job forced to fail publishes nothing. | Owed. |
| PUB-6 | Withdrawn; see PUB-17. |
| PUB-17 | `install.sh` against the test release on Debian 12 (x86-64 and arm64 containers) and on this Mac: an install passes; a changed archive is refused by its checksum; a checksum changed to match is refused by provenance; no `gh` is refused with the hand command; `--archive --bundle` installs offline with the network cut. | Run 2026-11-21 on macOS with `release/public/test-install.sh`: an unstamped script refuses; an offline install without `--bundle` refuses naming it; a Sigstore bundle that is not the archive's is refused by `cosign verify-blob` ("was not signed by"), rerun with cosign 2026-11-21; a changed archive fails its SHA-256; an archive with a second top-level entry is refused before unpacking; `--no-provenance` installs and prints UNCHECKED INSTALL. A real provenance pass, the download path and the Linux containers are owed until the first workflow release. |
| PUB-7 | `install.sh` with an archive built against another key (made by the test) is refused and leaves nothing unpacked. | Run 2026-11-21 on macOS: `release/public/test-install.sh` against the signed test release; a copy of `install.sh` pinning another key refuses with "another release key" and leaves no install. The check is the same either way round (pinned key versus the key the engine prints), so a script pinning another key stands in for an archive built against another key. |
| PUB-8 | Withdrawn; see PUB-12. |
| PUB-12 | On the Mac, `test-install.sh` installs into a throwaway home: `~/.local/bin/anet version` prints release 1, `current` points at `releases/1`, and a second install of release 1 is refused. A Debian 12 container without `libgomp1` or `libvulkan1` is refused with the package names; with it, the service answers `GET /health` after the install (systemd container of specs/0053). On the Mac, `anet version` from `~/.local/bin` prints the release. | Measured 2026-11-21 on Ubuntu 24.04 arm64 (Docker): `release.sh`'s Linux build of `anet-cli` with the distro's Vulkan headers (1.3.275) and `glslc` finishes, and `ldd anet` lists `libvulkan.so.1` and `libgomp.so.1`. The install runs are owed. |
| PUB-9 | Withdrawn; see PUB-15. |
| PUB-15 | The first real release's registry pages show `0.<n>.0` with a provenance or trusted-publisher mark; a rerun of the step fails on the existing version. Before that, `uv build`, `npm pack`, `dotnet pack` and `cargo publish --dry-run` pass locally with the new names. | Owed. |
| PUB-10 | The README's diff, and its commands run as written in PUB-6. | Owed. |
| PUB-11 | The threat model's and TODO.md's diffs. | Owed. |

## Design

**Two repositories.** The private `antinet-ai/antinet` builds and signs; the public `antinet-ai/anet` only receives. The publish job pushes to the public repository with a fine-grained token limited to that repository's releases and contents. Each archive's Sigstore certificate names the private repository's workflow and tag as its identity, so `cosign verify-blob` checks it without any access to that repository: the bundle is a release asset and the signature is in Sigstore's public log (which therefore shows the repository and workflow names). GitHub's own attestations were the first choice; they need Enterprise Cloud for a private repository (status log).

**What each check proves.**
- The SHA-256 proves the download is the file the release page lists. It protects against a broken or swapped mirror, nothing more.
- The Sigstore signature proves the archive was signed by `release.yml` in `antinet-ai/antinet` running for the named tag. This is the check that ties a stranger's download to Antinet.
- The key id comparison proves the binary carries the release key the install script pins, so a later `anet update` accepts only releases signed by that key (specs/0054). It cannot prove anything on its own, since a forged binary could print any ids; it matters together with the signature.
- From then on, the installed engine checks each update itself (REL-3), and `anet serve` checks its own folder at every start (REL-9).

**The key in the environment.** The user chose GitHub Actions. The key never touches a developer machine after its creation, and it is released only to a job that runs on a `release-*` tag, which only an administrator can push (PUB-14). The alternative, building on runners and signing afterwards on an offline machine, keeps the key off GitHub entirely; it was not chosen because the macOS and Linux builds would then need a second, manual step per release, and because `release.sh` signs the SBOM and the folder together. Moving the signing step offline later changes only where `release.sh`'s signing half runs, so it is reversible.

**Release numbers and versions.** Releases keep the whole number `release.sh` takes (anti-rollback compares it). The SDKs take `0.<n>.0`, so `antinet 0.4.0` goes with release 4 and a reader can match them without a table. At 1.0 this mapping is revisited.

**The macOS layout.** macOS has no service install (specs/0053). A per-user folder under `~/.local/share/anet` (beside, not inside, the default site home `~/.anet`) needs no root, and `anet serve` still refuses a changed release folder at start (REL-9). `anet update` stays refused on macOS, so the preview updates there by running `install.sh` again.

**libgomp and libvulkan.** Linking OpenMP statically is possible but changes the build of every crate that uses llama.cpp and is not measured. The Vulkan loader is loaded by every Linux build because llama.cpp's Vulkan backend is compiled in. The preview keeps both dynamic and checks for them at install. Static linking stays open in TODO.md.

**Alternatives considered:**
- *Making `antinet-ai/antinet` public.* Not chosen by the user.
- *Our own build machine.* Not chosen by the user; it would need one machine per platform.
- *minisign or GPG signatures on the archives.* Not chosen: they would add a second key to keep, while the provenance already binds the archive to the workflow and the release key already binds every later update.
- *Homebrew, apt and rpm packages.* Not now; specs/0054 left packages out, and `install.sh` covers the preview.

**Reversible:** the names of the public repository and the archives, the version mapping, moving the signing offline, and adding Windows and the vision tier.

## Risks and open questions

- The release key does not exist yet. He makes it on a machine he controls with `anet-sign keygen`, stores `signing-key.json` as the environment's secret and deletes the local copy, and puts `public-key.json` and its key ids in the workflow and in `install.sh`. That is his step, as are creating the public repository, the environment, the publish token and the four registry accounts with their trusted publishers.
- A GitHub organisation owner can change the environment's rules. The approval rule protects against a stray tag, not against an owner.
- The previews ship with the release gates open (inference speed, the threat findings, the x86 and Windows runs, the security contact). The README says so.
- Linux x86-64 has had no native run of the service and releases yet (TODO.md "Not yet verified"); the first `ubuntu-24.04` release run and PUB-8's container check are that run.

## Status log

- 2026-11-21: Drafted from the decisions of 2026-11-21 (public releases repository, GitHub Actions as the build machine, registry names, previews now) and a reading of `release.sh`, the release module and the SDK manifests.
- 2026-11-21: Approved by Ibrahim Rayamah ("Approve, build it").
- 2026-11-21: Corrected during implementation and put to Ibrahim Rayamah for approval: PUB-8 withdrawn and replaced by PUB-12. `~/.anet` is the default site home (`anet-cli/src/home.rs`), so macOS releases go under `~/.local/share/anet`; the Linux release links llama.cpp's Vulkan backend, so the engine needs `libvulkan.so.1` (measured on Ubuntu 24.04), and an installed engine is updated rather than installed again.
- 2026-11-21: Ibrahim Rayamah chose the old glibc container after the measurement that an `ubuntu-24.04` build needs GLIBC_2.39 (`objdump -T anet`): PUB-1 withdrawn and replaced by PUB-13, Linux releases built in an AlmaLinux 8 image (manylinux_2_28) with GCC 14, clang 22, Vulkan headers 1.3.283 from the distribution and `glslc` built from shaderc v2026.4.
- 2026-11-21: The glibc 2.28 build failed: the pinned llama.cpp (`vendor/sheredom/subprocess.h` in llama-cpp-sys-2 0.1.154) calls `posix_spawn_file_actions_addchdir_np`, which glibc has from 2.29 only, with no fallback. Ibrahim Rayamah chose glibc 2.34 over carrying a patched llama.cpp: PUB-13 now builds on `manylinux_2_34` (AlmaLinux 9), where clang 22, Vulkan 1.4.341, `glslc` 2026.1 and SPIRV-Headers come from the distribution. RHEL 8 is out; RHEL 9 and 10, Debian 12 and 13, and Ubuntu 22.04 and 24.04 are in.
- 2026-11-21: PUB-12 (replacing PUB-8) approved by Ibrahim Rayamah ("Approve PUB-12").
- 2026-11-21: Setting up: GitHub refused required reviewers on the environment (Enterprise only for private repositories). Ibrahim Rayamah chose a tag ruleset as the gate and an offline backup of the signing key: PUB-2 withdrawn and replaced by PUB-14.
- 2026-11-21: The offline backup of the release signing key is the login Keychain item `anet-release-signing-key` on Ibrahim Rayamah's Mac (base64 of `signing-key.json`, local, not synced), checked to read back byte for byte; the working copy was erased. Moving it to removable encrypted media later takes it off the development machine, as specs/0054 asks.
- 2026-11-21: npm refused the first publish of `anet` (E403, "too similar to existing packages net, antd, anser…"). Ibrahim Rayamah chose `antinet` on npm, matching PyPI and NuGet: PUB-9 withdrawn and replaced by PUB-15; the Node SDK is imported as `antinet`.
- 2026-11-21: `antinet@0.0.1` published to npm by hand (staged, then approved by Ibrahim Rayamah) so the workflow can be its trusted publisher. The four SDKs carry Apache-2.0 (`LICENSE` from apache.org, SHA-256 cfc7749b…; `license` in `Cargo.toml` and `pyproject.toml`, `package.json`, `PackageLicenseExpression` in the `.csproj`), chosen by his delegation ("use the appropriate license, not MIT"): permissive for libraries vendors link, with a patent grant. crates.io needed a licence field to accept `anet-client`; `cargo publish --dry-run`, `uv build`, `npm pack --dry-run` and `dotnet pack` pass with it.
- 2026-11-21: First run of `release.yml` on `release-1` (run 44893781933) failed on macOS before anything was attested or published: `anet-sbom` runs `cargo metadata --locked --offline`, which needs every crate in the lock file in the cache, also crates only other platforms build, and a fresh runner holds only what it compiled. `release.sh` now runs `cargo fetch --locked` before the build (checked on an empty `CARGO_HOME`: the offline metadata then succeeds). Nothing reached `antinet-ai/anet`, so the tag `release-1` was moved to the fixed commit.
- 2026-11-21: Second run (44895044460): macOS built and signed the release, then `actions/attest-build-provenance` failed because GitHub stores attestations for private repositories only on Enterprise Cloud. Ibrahim Rayamah chose Sigstore keyless signing: PUB-4 and PUB-6 withdrawn and replaced by PUB-16 and PUB-17; `install.sh` checks with `cosign verify-blob`; the build jobs no longer stop each other on failure (`fail-fast: false`), while publishing still needs all three. Nothing reached `antinet-ai/anet`, so `release-1` moves again.
