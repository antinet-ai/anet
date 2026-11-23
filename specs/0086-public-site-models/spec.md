# 0086 Public site models: bundle import over the service and signed models on the release page

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The gap that roomnet hit after release 1 (specs/0079): an outsider can install anet but cannot put a decision model on a site without a source checkout. AGENTS.md section 1 (only the controlled build machine makes releases, every release is signed) and section 2 (verify every model's signature before loading, log every model change) |
| Affects | `engine/crates/anet-serve` (new route `POST /v1/bundles`, a shared signed-bundle reader used by it and by `POST /v1/vision/bundles`, new errors); `engine/crates/anet-cli` (`anet import <bundle directory>`); `engine/scripts/release.sh` and `release-archive.sh` (`anet-sign` as its own archive beside the release); new `release/models/check-key.sh`; new `tools/anet-detector-export`; new `release/models/build-models.sh`; `.github/workflows/release.yml` (a `models` job, model assets on the release page); `release/public/release-notes.sh`, `release/public/README.md`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-22, by delegation ("write the spec and do it now") |

## Problem and outcome

Release 1 lets anyone install a signed anet with one command. It stops there for decision models. A person who clones roomnet, or any site that wants the sensor-pattern scorer or an object detector, needs three things the release does not give:

- A way to put a vendor-signed decision bundle into the site's model store. `anet import` takes only GGUF files, which the service signs with the site key. Vendor-signed decision bundles and the OpenVINO runtime bundle are imported today only by a program that stops the service and opens the store directly. roomnet carries such a program (`rnet-import`), and it builds only against the private `anet-trust` and `anet-access` crates.
- The signing tool. `anet-sign` is built by `release.sh` but not put in the archive.
- The models. The sensor-pattern model, the detector and the runtime bundle exist only on developer disks.

Outcome:
- `anet import <bundle directory>` puts any signed, non-vision bundle into a running site, as an Engineer, through the service, with the import logged. No source checkout and no stopped service.
- Each release page carries the OpenVINO runtime bundle for each platform, the sensor-pattern model and an object detector, signed on the build machine with Antinet's models key, each with a SHA-256 and a Sigstore signature, and the models public key.
- A site that wants them starts `anet serve --vendor-keys antinet-models-key.json=inference-runtime,sensor-pattern,object-detection` and imports them. A site that does not pass that key trusts none of them.
- `anet-sign` is on every release page, beside the archive, for sites and vendors signing their own models.

## Intent

A site gets Antinet's decision models from the public release page and imports them over the service, with the same signature checks and logs as every other import.

## Context

- Read from source, 2026-11-22: `POST /v1/vision/bundles` (specs/0032, VMT-5) already reads a signed bundle from the request body as the envelope followed by each listed file, checks the envelope against the store's trust anchors before reading any file, stages the files privately, inspects ONNX files for external data (specs/0037, OVN-5) and calls `ModelStore::import`. It is Unix-only and tied to the vision worker (chip check, config check, free-space check).
- Read from source: `ModelStore::import` checks the signature, the signer's allowed roles and kinds, every file's digest and the caller's `ImportBundle` permission, and records `BundleImported` itself.
- Read from source: `anet serve --vendor-keys <public key file>=<roles>` already adds a vendor trust anchor limited to the named roles. A site without it trusts only its own site key, for explanation, embedding and typed-decision roles.
- Read from source: `release.sh` builds `anet-sign` and copies only `anet anet-worker anet-access anet-audit` and `anet-typed`.
- Measured 2026-11-22: the official OpenVINO 2026.4.1 archives under `https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.4.1/` have SHA-256 `e5929a0c…a537` (macOS 12.6 arm64), `e2541afe…982b` (Ubuntu 22 x86-64) and `09712347…cf1` (Ubuntu 22 arm64), matching Intel's `.sha256` files. The Ubuntu 22 builds need glibc 2.35.
- Read 2026-11-22: `models/sensor-pattern/provenance.json` records the TSPulse checkpoint `ibm-granite/granite-timeseries-tspulse-r1` at commit `2e64fcdc2a06d3565dfadaf0065c0ab5055f80f2`, `config.json` SHA-256 `e33230f4…6c8d8b` and `model.safetensors` SHA-256 `57fa03b6…e556b9ac`, exported by `tools/anet-sensor-export`.
- Read from source: the object-detection task (`anet-objects`) takes a single-stage detector with one `[1, 4 + classes, anchors]` output and no objectness. That is the YOLOv8 and YOLO11 export layout.
- Measured 2026-11-22: the YOLO11n weights at `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt` are 5.4 MB with SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. No ONNX export of them is published by their maker; third-party ONNX uploads exist but are not traceable to the weights, so the export runs on the build machine.
- **Decided by delegation, 2026-11-22:** the public detector is YOLO11n, exported to ONNX on the build machine from the pinned official weights with a pinned exporter version (the strictest option that can be checked: every byte traces to a pinned input).

## Scope

In:
- The service route and the CLI command for signed, non-vision bundles.
- One shared reader for signed bundles, used by the new route and the vision route.
- `anet-sign` in the archive.
- A detector export tool, a models build script, the release workflow's models job and the model assets on the release page.

Out:
- Changing which bundles a site trusts by default. The models key is trusted only when the site names it with `--vendor-keys`.
- Vision bundles over the new route. They keep `POST /v1/vision/bundles`, which checks the chip and the config.
- Language models on the release page. They are public on Hugging Face and the site signs them on import.
- The service unit of `anet service install` passing the models key. A site that wants it edits its unit; adding a setting for it is a later spec.

## Requirements

| ID | Requirement |
|---|---|
| PSM-1 | WHEN a caller permitted `ImportBundle` sends `POST /v1/bundles` with the `x-anet-envelope-bytes` header and a body holding a bundle envelope followed by each file its manifest lists, in order, the service SHALL check the envelope against its trust anchors before reading any file, stage the files privately, and import the bundle into the model store, answering its digest, role, version, signer and whether it was already imported. |
| PSM-2 | IF the caller is not permitted `ImportBundle`, THEN the service SHALL refuse before reading the body. |
| PSM-3 | IF the envelope does not verify against a trust anchor that allows its signer, role and kind, a file's length or digest differs from the manifest, the body ends early or runs past the last file, the files together exceed the site's `model_max_import_bytes`, or an ONNX file names external data, THEN the service SHALL refuse the import with a reason naming the failed check, record a `bundle_import_refused` security event with the caller's pseudonym and what is known of the bundle, and leave nothing staged or stored. |
| PSM-4 | IF the bundle's role is a vision role, THEN the service SHALL refuse it on `POST /v1/bundles` and name `anet vision import` in the reason. |
| PSM-5 | WHILE another model import (`POST /v1/models/import` or `POST /v1/bundles`) is running, the service SHALL refuse a second one as busy. |
| PSM-6 | The vision route SHALL keep its behaviour, errors and security events of specs/0032 and read its body through the same shared reader as PSM-1. |
| PSM-7 | WHEN `anet import` is given a directory holding a bundle envelope, the CLI SHALL send the envelope and the listed files to `POST /v1/bundles` and print the digest, role, version, signer and outcome; given a file, it SHALL keep the GGUF import of specs/0067. |
| PSM-8 | Withdrawn 2026-11-22 (status log): every release archive SHALL contain `anet-sign`. Replaced by PSM-13. |
| PSM-9 | The release workflow SHALL build, on the build machine, the OpenVINO 2026.4.1 runtime bundle for each release platform, the sensor-pattern bundle and the object-detection bundle, from inputs whose SHA-256 values are pinned in `release/models/build-models.sh`, and SHALL stop with an error if any input's SHA-256 differs. |
| PSM-10 | The release workflow SHALL sign those bundles with the models key from the release environment's `MODELS_SIGNING_KEY` secret, at the release number as the bundle version, and SHALL stop with an error if the secret is missing or its public half differs from the committed `release/models-public-key.json`. |
| PSM-11 | The release page SHALL carry each model bundle as `anet-models-<n>-<name>.tar.gz` with its `.sha256` and Sigstore bundle, listed in `SHA256SUMS`, and the models public key as `antinet-models-key.json`; the release notes SHALL give the `--vendor-keys` value and the import commands. |
| PSM-12 | The detector export SHALL refuse weights whose SHA-256 differs from the pinned value and SHALL check that the exported ONNX file has one input `[1, 3, 640, 640]` and one output `[1, 84, anchors]`, with outputs matching the PyTorch model within a stated tolerance on fixed inputs. |
| PSM-13 | Each release page SHALL carry `anet-sign` for each release platform as `anet-sign-<n>-<platform>.tar.gz`, beside the release archive and outside its folder, with its `.sha256` and Sigstore bundle, listed in `SHA256SUMS`. |
| PSM-14 | The release page SHALL carry a Sigstore bundle of `antinet-models-key.json` from the release workflow, and the workflow SHALL stop if that file differs from the committed `release/models-public-key.json`. |
| PSM-15 | The detector bundle SHALL carry `labels.json` with one label per class, in output order, each of 1 to 64 bytes with no spaces, as the object-detection task takes them. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PSM-1 | `anet-serve` test `tests/bundles.rs`: a vendor-signed decision bundle imports over the socket, a second send answers `already_imported`, the import is recorded | Run 2026-11-22 on macOS, `signed_bundles_are_imported_over_the_service_and_refusals_recorded`: passes; the Engineer's import answers role, version 1, signer `vendor`, `already_imported: false`, the repeat `true` with the same digest, and `bundle_imported` names the digest. On a real site the same day (`anet setup`, `anet serve --vendor-keys`, the bundles from `build-models.sh` with a throwaway models key): the three bundles imported over the service with `anet import <dir>` and a repeat answered `was already imported` |
| PSM-2 | Same test file: an Operator session is refused with 403 | Run 2026-11-22: 403 |
| PSM-3 | Same test file: unknown signer, role outside the anchor, short body, extra bytes, ONNX with external data, over the size limit; each refused with its reason, a `bundle_import_refused` event, no staging left, and the refused detector imports as new afterwards | Run 2026-11-22: unknown signer 400 from the envelope alone (no file bytes sent), role outside the limited anchor refused by the store, short body 400 ("ended"), long body 400 ("longer"), external ONNX data 400 naming `model.onnx`, bound of 16 bytes 413; at least six `bundle_import_refused` records, three naming `object-detection`; the staging folder empty; the detector then imports with `already_imported: false` |
| PSM-4 | Same test file: a vision-role bundle is refused naming `anet vision import` | Run 2026-11-22: 400 with that reason |
| PSM-5 | Both import handlers take the one `model_import` lock | Read in the code 2026-11-22: `api/bundles.rs` and `api/model_import.rs` both `try_lock` `state.model_import` and answer `ModelImportBusy`; not driven by a test, as VMT-5's lock is not |
| PSM-6 | `anet-serve` `tests/vision.rs` passes unchanged | Owed: the suite is Linux-only and runs in the cgroup container; the run of 2026-11-22 was stopped before its tests when the Mac had 4 GB free and a cold build would have grown Docker's disk (TODO.md). The route compiles and passes clippy on macOS, where the vision module is built |
| PSM-7 | `anet-cli` test: `anet import <bundle dir>` against a running test service imports the bundle | Run 2026-11-22 on macOS, `list_status_run_and_import_work_over_the_socket`: prints `sensor-pattern v1 from vendor imported`, then `was already imported`; `--version` with a directory is refused. The first run found `block_in_place` panicking on the test's current-thread runtime, which a product embedding the service may use; the reader now blocks in place only on a multi-threaded runtime |
| PSM-8 | Withdrawn | — |
| PSM-9, PSM-10 | `release/models/build-models.sh` run here with a throwaway key; `check-key.sh`; the first workflow run on a release tag | Run 2026-11-22 on macOS: the script downloaded every input, the hashes matched their pins, and it wrote the five archives (runtime linux-x86_64 93 MB, linux-aarch64 20 MB, macos-aarch64 19 MB, sensor-pattern 4.3 MB, object-detection 8.9 MB); the macOS runtime, sensor and detector bundles imported into a real site and both tasks loaded on them (PSM-12). `check-key.sh` passed for the matching key and stopped for the release key. `actionlint` passes on the workflow. Release run 45080149469 (tag `release-2`, 2026-11-22): the models job built and signed all five bundles. The first run (45075587981) stopped at `check-key.sh`, because the runner's OpenSSL 3.0 does not read the version 2 PKCS#8 keys `anet-sign` writes; the check now wraps the seed as version 1 (711ddbac), and nothing had been published |
| PSM-11, PSM-13, PSM-14 | The workflow's publish step on the next release tag; a model asset, an `anet-sign` archive and the models key checked with `cosign verify-blob` | `engine/scripts/test-release-archive.sh` passes with the tool-archive case (run 2026-11-22). Release 2 on `antinet-ai/anet` carries the three engine archives, the three `anet-sign` archives, the five model archives and `antinet-models-key.json`, each with `.sha256` and `.sigstore.json`, and `SHA256SUMS`. roomnet's `setup-site.sh` run against that page on macOS the same day (a scratch copy with the 0.6B test model in place of the 2.5 GB explanation download, for disk space): every asset matched `SHA256SUMS` and passed `cosign verify-blob` for `release.yml@refs/tags/release-2`, the site was set up, and the runtime, sensor-pattern and object-detection bundles imported over the service with signer `antinet-models-key` |
| PSM-12 | `tools/anet-detector-export` pytest and a run producing the detector bundle that the service imports and the object-detection task answers with | Run 2026-11-22: pytest 4 passed (`ANET_TEST_DETECTOR_WEIGHTS`); the export answers `[1, 84, 8400]` and differs from PyTorch by at most 3.1e-5 relative on OpenVINO CPU f32. On the real site, the imported bundle answered the maker's sample street photo with `bus 0.910` and three `person` boxes (0.888, 0.838, 0.831) |
| PSM-15 | Pytest and the real site | Run 2026-11-22: the first site run refused the published `labels.json` ("traffic light" holds a space); the export now writes `traffic-light` and checks every label, pytest checks it, and the task loaded with the file as published |

## Design

**One route for signed bundles, sharing the vision reader.** The new route and the vision route read the same wire format (envelope, then files in manifest order), so the reading, staging, ONNX inspection, drain of an already-imported bundle and store import move into one module. Each route passes what differs: its error constructors, its size limit, its manifest check (vision: shape and chip; general: not a vision role), its check of kept file contents (vision: config and change report) and a pre-staging check (vision: free space). The general route is not Unix-only, so it works on Windows too; it has no free-space pre-check, like the GGUF import, and a full disk fails the write with an I/O error and removes the staging folder.

**Authorisation.** `ImportBundle` on the engine, checked before the body is read, as the vision route does. The store checks it again and records the import.

**A separate models key.** The release key signs releases and is compiled into the binary; models are trusted per site and per role with `--vendor-keys`. Signing models with the release key would make every site that trusts a release able to be handed models without naming a key, which is weaker. The models key is made by the user like the release key (specs/0079): `anet-sign keygen` on a machine they control, the private half stored as `MODELS_SIGNING_KEY` in the `release` environment, the public half committed as `release/models-public-key.json`.

**Models built on the build machine from pinned inputs.** `release/models/build-models.sh` downloads each input, checks its pinned SHA-256, runs the two exporters with their locked Python environments, and signs with `anet-sign` from the Linux x86-64 archive the same run built. The workflow only calls the script, so it runs the same here with a throwaway key.

**Bundle version = release number.** The store's anti-rollback per role then follows releases, and a site can match a model to the release that published it.

**Alternatives considered:**
- *Publishing `anet-trust` and `anet-access` on crates.io so `rnet-import` builds.* Not chosen: it keeps a program that bypasses the running service, and it makes store internals a public API.
- *Shipping `anet-sign` only and letting each site sign the models itself.* Not chosen as the only path: the site would sign files it cannot trace, so the signature would prove nothing about where the model came from.
- *Third-party ONNX uploads of YOLO.* Not traceable to the weights.
- *Trusting the models key by default.* Not chosen: a site trusts only what it names.

**Reversible:** the asset names, the detector choice, the bundle version rule, and moving model signing offline.

## Risks and open questions

- `anet-sign` ships beside the release, not in it (PSM-13): an installed engine checks that a release folder holds exactly its listed files, so release 1's `anet update` would refuse a release 2 that added a file.
- The models key does not exist yet. Making it and storing it is the user's step, as the release key was. The models job fails until it is there, and the rest of the release is unaffected because the models job runs beside the platform builds.
- The Linux runtime bundles need glibc 2.35 (Ubuntu 22 builds), while anet itself needs 2.34. A site on glibc 2.34 gets a load error naming the missing symbol from the runtime. Recorded in TODO.md.
- The release run itself (PSM-9 to PSM-11) can only be verified by a release tag, which the user approves.

## Status log

- 2026-11-22: Drafted and approved by delegation ("write the spec and do it now") after the roomnet review showed outsiders stop at decision models.
- 2026-11-22: Changed during implementation, by the same delegation: PSM-8 withdrawn and replaced by PSM-13, because the release check (specs/0060 RLC-1) lists a release's files exactly and release 1 would refuse an update holding `anet-sign`; PSM-14 added when the roomnet setup showed the models key was the one page file without a signature; PSM-15 added when the first real-site run refused the published labels. The route records refusals as the existing `bundle_import_refused` event, so `anet-trust` is unchanged.
- 2026-11-23: `POST /v1/bundles` on Windows: `cargo test -p anet-serve --test bundles` passed 1 of 1 on the Windows box, over the named pipe.
