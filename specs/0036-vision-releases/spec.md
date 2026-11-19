# 0036 The vision tier in signed releases

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The vision half of signed updates, left by specs/0054 ("the vision half stays with 0036"), which ends specs/0030 VIS-11. AGENTS.md section 1 (only a controlled build machine makes releases and every release is signed; update bundles are fuzzed), section 2 (verify every update before loading it; a CycloneDX SBOM listing every library; five years of security updates), section 3 (keep every old version and keep rollback possible) |
| Affects | `anet-trust` (`vision_archive`: the archive's writer and checked reader, with a fuzz target); `anet-sign` (`vision-archive`); `anet-cli` (the release check, install and start check with the archive; `--vision` and `--vision-install` from an installed release); `anet-sbom` (`--vision-lock`); `engine/scripts/release.sh` (`--vision`); `vision/scripts/build.sh` and `vision/CMakeLists.txt` (the source record); `specs/0030` (VIS-11 withdrawn); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-19 ("finish all") |

## Problem and outcome

The vision tier runs at no site: specs/0030 VIS-11 keeps `anet-vision` out of every release until signed updates exist, and specs/0054 gave signed updates to the engine only. A site that wants cameras today must copy an unsigned build onto the machine by hand, and nothing checks it before it starts, puts it back after a failed update, or lists its libraries.

The outcome: on Linux the build machine can add the vision worker to an engine release; it is signed with the release, unpacked under root by `sudo anet update`, checked again at every start, rolled back with the engine, and listed library by library in the release's SBOM. A site then runs `anet serve --vision` on signed code only.

## Intent

Ship `anet-vision` inside the engine's signed release, as one archive that is checked before it is unpacked and whose unpacked tree is checked against it at every start.

## Context

Checked on 2026-11-19.

- Read from our code: a release is a flat folder of named files under one DSSE envelope with each file's size and SHA-256 (specs/0054 REL-2, specs/0060 RLC-1); `check_release` requires exactly those files; the install copies each file while hashing it into `releases/<n>.partial`, renames it into place, and `anet serve` from an installed release hashes every file again before it starts (REL-9).
- Measured on the RV1126B build (`build_rknn/install`): 287 regular files, 47 symbolic links (library version links such as `libz.so -> libz.so.1`) and their directories, 114 MB. The bundle format has no paths with folders, no links and no modes.
- Read from our code: `anet serve --vision <executable> --vision-install <dir>` starts the worker with `<dir>/lib` as its library path and the executable's folder as its working directory (specs/0031); its data is in `--vision-data`, outside the install.
- Read from our code: the worker's imported upgrade, model upload and certificate routes already refuse with errors naming specs/0032 or specs/0036 (specs/0031 VW-12); updates of the tier therefore need no route of the worker.
- Read from source: the vision build's version comes from Git tags when Git metadata is present (`cmake/AnetVisionVersion.cmake`); builds in containers run on a copy without `.git`, so the build cannot always find its commit by itself.
- Read from our code: `anet-sbom write` lists the engine's crates and signed bundles; `vision/third-party.lock` pins every library, binary, model, font and media item of the tier by URL and SHA-256 (specs/0030 VIS-4) and nothing reads it into the SBOM (TODO.md).

## Scope

In: the archive and its rules; adding it to a release; its check, install and start check; the vision options from an installed release; the source record of the vision build; the SBOM's vision items; withdrawing VIS-11; Linux runs here.

Out: building the vision tier inside `release.sh` (it builds in its own images, specs/0030); the per-chip packages of specs/0030 VIS-8; Windows and macOS, which have no vision worker; the release key's custody (specs/0054, Out).

## Requirements

| ID | Requirement |
|---|---|
| VRL-1 | `anet-trust` SHALL write a vision archive from an install directory as a POSIX ustar stream of directories, regular files and symbolic links only, in byte order of their paths, with owner 0, group 0, time 0, mode 0755 for directories and for files with any execute bit and 0644 for other files. IF the directory holds any other kind of entry, a path that is not UTF-8, longer than ustar can hold or with a component `.` or `..`, or a link whose target is absolute or leaves the tree, THEN writing SHALL fail and name it. |
| VRL-2 | Reading a vision archive SHALL accept only what VRL-1 writes: ustar headers with valid checksums, the three kinds, relative paths without empty, `.` or `..` components, each path once, a parent directory before what it holds, links whose targets stay in the tree, at most 20,000 entries and at most 4 GiB of file content, and the two zero blocks at the end with nothing after them. IF any of these fails, THEN reading SHALL refuse and name the entry. |
| VRL-3 | `anet-sign vision-archive <install directory> <archive>` SHALL write the archive of VRL-1 to a new file and refuse to replace an existing one. |
| VRL-4 | `engine/scripts/release.sh --vision <install directory>` SHALL, on `linux-x86_64` and `linux-aarch64` only, refuse unless `<install>/bin/anet-vision` is a file and `<install>/share/anet_vision/source.json` names the commit the release is built from with no local changes; it SHALL then add `anet-vision.tar` (VRL-3) to the release before it is signed, and pass `vision/third-party.lock` with the install's vision target, from `source.json`, to the SBOM (VRL-10). |
| VRL-5 | On Linux a release SHALL hold either exactly the files of specs/0060 RLC-1 or those and `anet-vision.tar`; on other platforms a release holding `anet-vision.tar` SHALL be refused. This replaces REL-3's file rule for Linux only. |
| VRL-6 | WHEN a release holding `anet-vision.tar` is installed, the archive SHALL be read (VRL-2) from the copy just hashed, and its entries created under `releases/<n>.partial/vision`: directories with mode 0755, files with the archive's mode, links as links, all owned by root; each file's bytes SHALL be written as read from the archive. IF reading or any creation fails, THEN nothing SHALL be renamed and the partial folder SHALL be removed (REL-4). |
| VRL-7 | WHEN `anet` runs from a release folder that holds `anet-vision.tar` and the unpacked `vision` folder (an installed release), it SHALL, after REL-9, compare `<release>/vision` with the archive: every entry of the archive present with the same kind, mode, size and SHA-256 or link target, and no other entry. IF they differ, THEN it SHALL refuse to start and name the first difference. |
| VRL-8 | WHILE `anet serve` runs from an installed release, `--vision` SHALL name `<release>/vision/bin/anet-vision` and `--vision-install` SHALL name `<release>/vision`, after links are resolved; IF either names anything else, the release holds no vision archive, or its tree is not unpacked (a release folder not yet installed), THEN `anet serve --vision` SHALL refuse. Without an installed release (a development build), the options keep their meaning from specs/0031. |
| VRL-9 | `vision/scripts/build.sh` SHALL write `share/anet_vision/source.json` into the install with the vision target, the commit it was built from and whether the tree had local changes, from Git when present or from `ANET_VISION_SOURCE_COMMIT` and `ANET_VISION_SOURCE_CLEAN` when the copy has no Git metadata; without either, the build SHALL fail. |
| VRL-10 | `anet-sbom write --vision-lock <file> --vision-target <target>` SHALL add one component per item of `vision/third-party.lock` that names no targets or names that target, except items of kind `media`, which no package carries; each with its name, version, licence, kind, SHA-256, and its URL or, for an item of the artifact store, its store path. It SHALL refuse a lock it cannot read, of another schema, or with such an item lacking any of them, and either option without the other. |
| VRL-11 | The archive reader SHALL have a fuzz target, run for at least 30 minutes with no finding before this spec is Implemented. |
| VRL-12 | specs/0030 VIS-11 SHALL be marked withdrawn, replaced by VRL-4 to VRL-8. `security/threat-model.md` SHALL describe the archive as a way in and its controls; TODO.md SHALL record what is left. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VRL-1 | `anet-trust` unit tests: a tree with files, an executable, a nested directory and a version link round-trips to the same bytes twice; a device, a link out of the tree, an absolute link and a long path are refused. | Run 2026-11-19 on macOS: `cargo test -p anet-trust --lib vision_archive`, 10 passed: a tree with an executable, nested folders, a version link and a link up a level writes the same bytes twice, unpacks with modes 755 and 644 and its links, and archives again to the same bytes; a link out of the tree, an absolute link, a dangling link and a socket are refused, as is a 300-byte path. |
| VRL-2 | Unit tests: each refusal (checksum, kind, `..`, duplicate, child before parent, escaping link, trailing data, entry and size bounds) on crafted archives. | Same run: a bad checksum, a hard-link entry, a `..` component, a repeated path, paths out of order, a file before its directory, links that leave the tree, are absolute or point at nothing, a byte after the end, a missing end block, an archive that ends inside a file, padding that is not zero, and 20,001 entries are each refused; the fuzz seed reads. |
| VRL-3 | `anet-sign` test: archive written; existing output refused. | Run 2026-11-19 on macOS: `a_vision_archive_is_a_new_file_and_never_replaces_one` passed: the archive reads back, a second write to the same path is refused with the first file unchanged, and a tree with an escaping link leaves no file. |
| VRL-4 | `release.sh` run in the Linux container with a stub install: refused without `source.json`, with another commit and with local changes; accepted with the right one, the archive listed in the manifest. | Run 2026-11-19 and 2026-11-20 in the Linux arm64 container from a committed clone, with the RV1126B install and a test key: `release.sh --vision` refused a missing `source.json`, another commit, local changes, an `x86-64` target on `linux-aarch64` and a malformed record, each with its reason, then built release 7 with `anet-vision.tar` (113 MB) listed in its signed manifest. |
| VRL-5 | `anet-cli` release tests: a Linux release with and without the archive passes; a macOS release with it is refused. | Run 2026-11-20 on macOS: `cargo test -p anet-cli release::`, 13 passed: a Linux release with the archive checks and installs, a macOS release with it is refused naming the archive, an offered folder with its own `vision` folder is refused. |
| VRL-6 | Linux install test: the tree unpacked with its modes and links; a damaged archive leaves no release and no partial folder. | Run 2026-11-20 on Linux arm64 under systemd (`tests/linux-service/vision-release.sh`, release 7 installed with `anet service install`): the tree is unpacked root-owned, 288 files and 47 links, every link inside the tree, nothing writable by others. macOS unit test: a damaged archive leaves no release, no partial folder and no record. |
| VRL-7 | Linux test: a changed file, a changed mode, a changed link and an extra file each refuse the start. | Same Linux run: `anet version` from the installed release checks the tree; a planted library, a changed library and a changed mode each make `anet version` fail and the service fail to start, naming the entry, and the restored tree starts again. macOS unit tests: an extra file and a changed mode are found; an offered folder without its tree has nothing to compare. |
| VRL-8 | `anet-cli` tests of the option rule with an installed release and without one. | Same Linux run: `anet serve --vision` from the installed release with a copied worker, or with another install folder, is refused naming the option and the expected path. macOS unit tests: a path through a link to the release's own tree is taken; a release without the archive and a folder whose tree is not unpacked are refused. |
| VRL-9 | A build with and without Git metadata and without the variables. | Run 2026-11-19 on macOS: `vision/test/test_source_record.py`, 3 passed: a Git checkout records its commit and `clean` true, then false after a change; a copy without Git is refused without the two variables and recorded with them; a short commit, a `clean` other than true or false and an unknown target are refused. The three build scripts call it after their install step; a full vision build with it is owed to the build machine (TODO.md). |
| VRL-10 | `anet-sbom` test: the lock's items appear as components; a malformed lock is refused. | Run 2026-11-19 on macOS: `cargo test -p anet-sbom`, passed, with the lock tests (items for the target kept, other targets and media left out, the real lock read, five malformed items and another schema refused). Release 7's SBOM lists 31 vision items for `rv1126b`, each a dependency of the engine. |
| VRL-11 | `cargo fuzz run vision_archive` for 30 minutes. | Run 2026-11-19 on macOS: `cargo +nightly fuzz run vision_archive` for 1,800 seconds, 19,275,015 runs, no finding. |
| VRL-12 | The diffs. | Done 2026-11-19: specs/0030 VIS-11 marked withdrawn; `security/threat-model.md` names the archive in way in 15 and gains two rows (the archive's controls, the build's source), and its vision rows no longer say the tier is kept out of releases; TODO.md updated. |

## Design

**One archive in the release.** The bundle format stays flat and its fuzzed parser unchanged; the tree travels as one more signed file. A tar archive is the plainest container that keeps links and modes, and only the subset VRL-1 writes is read, so no extension, sparse file, hard link or device ever reaches the unpacker. The reader works on bytes already hashed against the signed manifest, so it sees only what the build machine signed; it is fuzzed anyway, as AGENTS.md asks of every update reader.

**Checked at every start.** The engine's executables are hashed before each start (REL-9); the vision tree gets the same treatment against the archive beside it, so a file changed under the release's folder stops the service instead of running.

**The site cannot point the worker elsewhere.** From an installed release the vision options must name the release's own copy, so the signed tree is the only one a site's service starts.

**Where the commit comes from.** The vision tier builds in its own container images, often from a copy without `.git`; the build writes what it was built from, and the release script refuses a tree that does not match its own commit. This trusts the build machine, as every other part of the release does.

**Alternatives considered.** *Paths with folders in the bundle manifest.* Rejected: it changes the fuzzed format every bundle kind shares, and still carries no links. *A second, separate vision release.* Rejected: the service and the worker speak one protocol version, so they must change together and roll back together. *Unpacking at every start into a temporary directory.* Rejected: 114 MB written per start on small devices, and a temporary tree the engine's account can change while it runs.

**Trade-offs.** The tree is stored twice (archive and unpacked), about 230 MB per release on the RV1126B build. Every start hashes it, which costs a few seconds on an A55 core. Both are reversible: a later spec may drop the archive once the unpacked tree carries its own signed list.

## Risks and open questions

1. **Writes into the install.** If the worker writes below its install directory, a root-owned tree breaks it. Checked 2026-11-20: the real worker started and answered from release 7's installed tree mounted read-only (`the_real_worker_listens_on_nothing_and_refuses_what_waits`, passed; one earlier run lost its connection at the third refused route and passed when rerun, recorded in TODO.md).
2. **The model-protection guard and chip SDK libraries** are closed binaries inside the tree; signing them shows they are the ones built, not what they do (specs/0030, Risks 1).

## Status log

- 2026-11-19: Drafted and approved by Ibrahim Rayamah by delegation ("finish all", after the list of what is left of the vision tier). Decided under that delegation, as the strictest option verifiable here: the archive inside the engine release rather than a separate bundle; a ustar subset with nothing but directories, files and in-tree links; a check of the unpacked tree at every start; the vision options fixed to the release's own copy.
- 2026-11-20: VRL-7 and VRL-8 corrected under the same delegation after the first Linux run: `anet service install` runs from the offered release folder, which holds the archive but no tree yet, and REL-9 checks that folder as the running release. The tree is compared whenever the folder holds it; a folder without it serves no vision.
- 2026-11-20: Moved to Implemented by Ibrahim Rayamah's instruction ("finish all"), every evidence row run. Owed elsewhere (TODO.md): a full vision build that writes its own `source.json` on the build machine, and the same on an x86-64 machine.
