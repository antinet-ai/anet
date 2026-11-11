# 0006 Release SBOM

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The rule in AGENTS.md section 2 that each release produces a CycloneDX SBOM listing every library and model, and the Cyber Resilience Act's Annex I Part II (1) duty to document a product's components in a commonly used, machine-readable bill of materials |
| Affects | New crate `anet-sbom`; `anet-trust` (`envelope.rs` or `lib.rs` for the SBOM payload type); `engine/Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

Every release of the engine comes with one signed, machine-readable bill of materials that names the engine build, every Rust crate compiled into it with the hash of its source package, and every signed bundle shipped with it (the OpenVINO runtime and the models) with the hash of every file, so that a vulnerability in any of them can be traced to the affected release without guesswork.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

### The duty

- Cited, Regulation (EU) 2024/2847, Annex I Part II (1), read from a mirror of the Official Journal text (springlex.netlify.app, "Source: OJ L 2024/2847, 20.11.2024"), since EUR-Lex itself returned no text to the tool used here: manufacturers shall identify and document vulnerabilities and components contained in products with digital elements, including by drawing up a software bill of materials in a commonly used and machine-readable format covering at the very least the top-level dependencies of the products. Secondary sources agree that the format is not fixed by the regulation (Article 13(24) lets the Commission specify it later), that "top-level dependencies" is a floor, and that the SBOM must be available to market surveillance authorities on reasoned request rather than public.
- Cited, AGENTS.md section 2: produce a CycloneDX SBOM listing every library and model in each release, and sign every release. This spec goes beyond the regulation's floor and lists every transitive dependency, because the engine is small enough for the full list to be exact.

### CycloneDX

- Cited, the CycloneDX specification repository: version 1.7 was released on 21 October 2025, is the current version (tag 1.7.2 of 17 September 2026), and is also ECMA-424 second edition. The JSON schema (`bom-1.7.schema.json`, draft-07, 315,722 bytes, plus `spdx.schema.json` and `jsf-0.82.schema.json` that it references) is the reference implementation.
- Read from that schema: the only required top-level fields are `bomFormat` (`CycloneDX`) and `specVersion`. `serialNumber`, if present, is `urn:uuid:` plus an RFC 4122 UUID, and the schema says every generated BOM SHOULD have a unique one even when its contents did not change. A component requires `type` and `name`; the types include `application`, `library`, `file` and `machine-learning-model`. A hash is `{alg, content}` with `alg` from a fixed list that includes `SHA-256` and `content` as hex. `licenses` is a list of either `{license: {id}}` (an SPDX identifier) or `{expression}`. `purl` asserts identity by package URL. `dependencies` is a list of `{ref, dependsOn}` keyed by `bom-ref`, and a component without dependencies must still appear with an empty list to be known as such. `metadata` holds `timestamp`, `tools.components` and `component`, the component the BOM describes. `externalReferences` items are `{url, type}` with types including `vcs` and `distribution`. `properties` items are `{name, value}`.
- Read from the purl specification's type definitions: a cargo purl is `pkg:cargo/<name>@<version>`, for example `pkg:cargo/rand@0.7.2`; a generic purl is `pkg:generic/<name>@<version>` with optional `checksum` and `download_url` qualifiers, for example `pkg:generic/openssl@1.1.10g?checksum=sha256:de4d501267da`.
- Read from `CycloneDX/cyclonedx-rust-cargo`: the official `cyclonedx-bom` library (0.8.1) supports CycloneDX 1.3, 1.4 and 1.5 only, and `cargo-cyclonedx` writes XML next to every manifest. Neither produces 1.7 or covers model bundles, so the engine writes the JSON itself and checks it against the official schema in its tests.
- Read from the Cargo registry index documentation: a registry entry's `cksum` is "A SHA256 checksum of the `.crate` file". Measured on the engine's `Cargo.lock`: 216 of the 225 resolved packages carry a `checksum` line (the registry crates); the workspace crates and the patched `llama-cpp-2` copy are path packages without one.
- Measured with `cargo metadata --format-version 1 --locked --offline` on the engine: 225 packages and 8 workspace members, each package with `name`, `version`, `source` (`registry+https://github.com/rust-lang/crates.io-index` or none for path packages), `license` and `id`, and a `resolve` graph whose nodes carry each dependency's `pkg` and `dep_kinds` (`null` for a normal dependency, `build` or `dev`, with an optional `target`). `--filter-platform <triple>` restricts the graph to one target.

### Our code

- Read from our code: a bundle's digest is the SHA-256 of its signed manifest payload (`sign_bundle_directory` returns `Sha256Digest::of_bytes(&payload)`), and the manifest lists every file with its size and SHA-256. `verify_envelope` takes the expected DSSE payload type and the trust anchors, so a second payload type for the SBOM can never be confused with a bundle manifest. `anet-sign` already parses a secret key file and writes an envelope next to a directory.
- Read from our code: the OpenVINO runtime bundle's entry `runtime.json` names `openvino_version` and the libraries, and its files are the compiled libraries from Intel's archive (specs/0005). A model bundle's role says whether it is a model (`Explanation`, `AlarmDecision`, `SensorPattern`) or the runtime.

## Scope

In scope:

- A tool, `anet-sbom`, that writes one CycloneDX 1.7 JSON document for one release target from the engine's resolved dependency graph and a list of signed bundles, and signs it with the vendor's key.
- Verification of a signed SBOM against the vendor's public keys.
- Checking the written document against the official CycloneDX 1.7 schema in tests.

Out of scope, recorded in TODO.md as goals:

- Running the tool on the controlled build machine as part of a release, which does not exist yet.
- Vulnerability matching against the SBOM (the 24-hour reporting duty), which needs a vulnerability source and a process.
- Model cards (`modelCard`) with training data provenance, which wait for the training spec; the SBOM leaves room for them.
- Building OpenVINO from source so its components can be named by commit rather than by downloaded file.

## Requirements

Written in EARS form. These terms are used:

- **A release description** is the release version, the source commit, the repository URL, the target triple and the creation time, all given to the tool, never read from the environment.
- **A bundle component** is a component made from a signed bundle: type `machine-learning-model` for a model role and `library` for the runtime role, named by its role and signer, versioned by the manifest version, hashed by the bundle digest, with one `file` subcomponent per listed file carrying that file's SHA-256.
- **The engine component** is the `application` the BOM describes: name `anet`, the release version, the source commit as a `vcs` external reference and as a property, and the target triple as a property.

| ID | Requirement |
|---|---|
| SBOM-1 | WHEN the tool runs, it SHALL write a document with `bomFormat` `CycloneDX` and `specVersion` `1.7` that validates against the official 1.7 JSON schema. |
| SBOM-2 | The document SHALL describe the engine component in `metadata.component` and SHALL name the tool and its version in `metadata.tools.components`. |
| SBOM-3 | The document SHALL hold one `library` component for every package in the engine's resolved graph for the given target that a workspace member reaches through normal or build dependencies, with purl `pkg:cargo/<name>@<version>`, the SPDX expression from the package's `license` where it has one, and for a registry package the SHA-256 of its `.crate` file from `Cargo.lock` as a hash. |
| SBOM-4 | The document SHALL NOT list a package reached only through development dependencies, and SHALL mark a path package (a workspace member or a patched copy) with the property `anet:source` naming its path relative to the engine, in place of a hash. |
| SBOM-5 | The document's `dependencies` SHALL hold one entry per listed component, keyed by `bom-ref`, whose `dependsOn` are exactly that package's normal and build dependencies in the resolved graph, with the engine component depending on every workspace member. |
| SBOM-6 | WHEN a signed bundle directory is given, the tool SHALL verify its envelope against the given trust anchors and SHALL add a bundle component; IF verification fails or the manifest's listed files differ from the directory's files by name, size or digest, THEN the tool SHALL refuse the whole run naming the bundle and the cause. |
| SBOM-7 | The document SHALL be the same bytes for the same inputs: components and dependencies sorted by `bom-ref`, no field read from the clock or the environment, and `serialNumber` derived from the SHA-256 of the document without it. |
| SBOM-8 | WHEN the document is written, the tool SHALL also write a DSSE envelope over its bytes with payload type `application/vnd.cyclonedx+json; version=1.7`, signed with the given secret key, and `anet-sbom verify` SHALL accept that envelope with the matching public keys and refuse it after any byte of the document changes. |
| SBOM-9 | IF any input is missing or malformed (no `Cargo.lock`, `cargo metadata` failing, an unreadable bundle, a release description field missing, a timestamp not in RFC 3339), THEN the tool SHALL exit with a non-zero status, name the cause, and leave no partial output file. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| SBOM-1 | A test runs the tool on the engine workspace with two signed test bundles and validates the output against `bom-1.7.schema.json` (with `spdx.schema.json`, `jsf-0.82.schema.json` and `cryptography-defs.schema.json`, which the 1.7 schema also references) using the `jsonschema` crate. | macOS arm64 and Linux arm64 in Docker, 2026-11-03: `document_describes_the_engine_its_crates_and_its_bundles` passes with no schema error. A document written for this engine at commit ec7f064 for `aarch64-apple-darwin` holds 167 components and 168 dependency entries. |
| SBOM-2 | The same test reads `metadata.component` and `metadata.tools.components`. | macOS and Linux: the engine component carries the release version, the `vcs` reference `<repository>@<commit>` and the `anet:source-commit` and `anet:target` properties; the tool is listed as `anet-sbom` 0.1.0. |
| SBOM-3 | The same test finds `anet-trust`, `openvino-sys` (with the `checksum` from `Cargo.lock` as its SHA-256 and `Apache-2.0` as its licence) and `llama-cpp-2` among the components. | macOS and Linux: the test reads the checksum straight from `Cargo.lock` and finds it as the component's `SHA-256` hash, with the licence expression `Apache-2.0`. |
| SBOM-4 | The same test checks that `tempfile`, a development-only dependency, is absent, and that `llama-cpp-2` carries `anet:source` `patches/llama-cpp-2` and no hash. | macOS and Linux: passes; `anet-trust` carries `anet:source` `crates/anet-trust` and `anet:workspace-member` `true`. 2026-11-04: failed from commit `0c46027` (specs/0014), which added the test-only member `anet-test-support`, until specs/0017 REV-9 left out members marked `release = false`; passes again on macOS arm64, and the test now also checks that `anet-test-support` is absent. |
| SBOM-5 | The same test checks that every component has a `dependencies` entry, that `anet-decide` depends on `openvino-sys`, and that the engine component depends on every workspace member. | macOS and Linux: passes for all nine workspace members. |
| SBOM-6 | Tests give a bundle signed by another key, a bundle whose file was changed after signing, a bundle with a stray file, and a directory that is not a bundle, and check each refusal; the good run shows a `machine-learning-model` component with the bundle digest and one `file` subcomponent per file with the manifest's digest. | macOS and Linux: `bundles_that_are_not_what_was_signed_are_refused` passes with no output file left; the good run lists `anet-alarm-decision` (two `file` subcomponents with sizes and digests, signer `vendor`) and `anet-inference-runtime` as a `library` with `anet:openvino-version` `2026.4.1`. |
| SBOM-7 | A test runs the tool twice with the same inputs and compares the bytes, and once with a changed timestamp and checks that only `metadata.timestamp` and `serialNumber` differ. | macOS and Linux: `document_is_reproducible` passes; the serial number is a version 5 UUID. |
| SBOM-8 | A test verifies the envelope, changes one byte of the document and verifies again, then verifies with another vendor's keys. | macOS and Linux: `envelope_verifies_the_exact_document` passes: `verify` prints the serial number, signer, release and target, refuses the changed document as signing a different document, and refuses the other keys. |
| SBOM-9 | Tests run the binary with each missing or malformed input and check the exit status, the message and that no output file exists. | macOS and Linux: `bad_inputs_are_refused_without_output` passes for a missing target, release version, timestamp and key, a timestamp that is not RFC 3339, an engine directory without a workspace, and a public key given as the signing key; no output and no temporary file remain. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the tests on macOS and on Linux in Docker. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for `anet-sbom` and `anet-trust` on macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the five tests pass on macOS arm64 and on Linux arm64 in Docker, where `cargo metadata` ran against the mounted engine and registry. Nothing has run on Windows. |

## Design

- **Crate `anet-sbom`**, a binary like `anet-sign` and `anet-audit`, depending on `anet-trust`, `serde`, `serde_json` and, for tests only, `jsonschema`. Commands: `anet-sbom write --engine <dir> --target <triple> --release-version <v> --source-commit <sha> --repository <url> --timestamp <rfc3339> --key <secret key file> --anchors <public keys file> [--bundle <dir>]... --out <file>` and `anet-sbom verify <file> --anchors <public keys file>`.
- **Licences.** Cargo's `license` field is an SPDX expression in most crates, but some older ones separate alternatives with a slash (`MIT/Apache-2.0`); the tool writes the field as an `expression` with each slash replaced by ` OR `, which is the meaning Cargo documents for the slash, and leaves a crate without a `license` field with no `licenses` entry rather than a guess.
- **Dependency graph.** The tool runs `cargo metadata --format-version 1 --locked --offline --filter-platform <triple>` in the engine directory and reads `Cargo.lock` for the checksums. It walks the resolve graph from every workspace member along normal and build edges only, so development dependencies never enter. `bom-ref` is the purl, which is unique per name and version. The patched `llama-cpp-2` and the workspace members are path packages and get `anet:source`.
- **Bundles.** For each `--bundle`, the tool reads the envelope, verifies it with the anchors (`verify_envelope` with the manifest payload type), parses the manifest, and hashes every listed file again, refusing any difference, so the SBOM never describes a bundle that is not what was signed. The component's purl is `pkg:generic/anet-<role>@<version>?checksum=sha256:<bundle digest>`.
- **Determinism.** Components and dependencies are sorted by `bom-ref`; the document is written with `serde_json` in one fixed key order; the serial number is a UUID whose bytes are the first 16 bytes of the SHA-256 of the document written with an empty serial number, with the RFC 4122 version and variant bits set to those of a name-based (version 5) UUID. Two runs with the same inputs are byte-identical, and a reviewer can recompute the serial number.
- **Signing.** The envelope is the same DSSE format as bundle manifests, with its own payload type constant in `anet-trust`, and the document is written first, then the envelope, each to a temporary file in the output directory renamed into place, so a failure leaves nothing behind.
- **Schema in tests.** The three official schema files are vendored under `crates/anet-sbom/tests/schema/` with their Apache-2.0 notice, and the tests validate every document they produce.

Alternatives considered:

- **`cargo-cyclonedx`.** Rejected: it produces CycloneDX 1.5 at most, XML by default, cannot name model bundles, and would be another tool to install on the build machine.
- **Parsing `Cargo.lock` alone.** Rejected: it has no licences and no dependency kinds, so development dependencies could not be excluded and licences would be missing.
- **A random serial number.** Rejected: it would make two builds of the same release differ, which hides real differences. The schema only says SHOULD.
- **Reading the commit from `git` inside the tool.** Rejected: the release process names what it builds, and a tool that reads the working tree could describe a dirty checkout.

## Risks and open questions

- A `--filter-platform` graph still includes dependencies gated on features not enabled for the release; `cargo metadata` resolves with the workspace's default features, which is what the release builds.
- The SBOM names Intel's OpenVINO libraries by file hash only; their version is the runtime descriptor's `openvino_version`, recorded as a property, not a purl Intel publishes.
- The jsonschema validation runs only in tests; the tool itself does not carry the schema, so a change to the writer that breaks the schema is caught by the test suite, not at release time.

## Status log

- 2026-11-03: Draft written from the CycloneDX 1.7 schema and purl type definitions, the Cargo registry documentation, `cargo metadata` on the engine, and a mirror of the CRA text.
- 2026-11-03: Reviewed and approved by delegation from Ibrahim Rayamah. The review added the licence normalisation rule (slash-separated Cargo licences) and confirmed the strictest verifiable choices: every transitive dependency rather than the regulation's top-level floor, hashes from `Cargo.lock` for registry crates, every bundle re-hashed against its signed manifest before it is listed, byte-identical output for identical inputs, and a signed document validated against the official schema.
- 2026-11-03: Implemented as `anet-sbom` with `write` and `verify`; `anet-trust` gained `Sha256Digest::of_reader` and `SBOM_PAYLOAD_TYPE`. The 1.7 schema references `cryptography-defs.schema.json` as well, so four schema files are vendored for the tests. Evidence recorded above; the spec stays Approved, not Implemented, until the tool has run on Windows and on the build machine; the out-of-scope items are in TODO.md under "Release SBOM goals".
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: `anet-sbom write` and `verify` on Windows, and the run on the release build machine once it exists. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, second pass (the same machine and toolchain as the first entry of this date). `anet-sbom write` on the Windows build (target `x86_64-pc-windows-msvc`, the CPU runtime bundle of specs/0007 included) wrote a CycloneDX 1.7 document of 310 components and its DSSE envelope; `anet-sbom verify` accepted it, and refused a copy with one byte changed ("The envelope … signs a different document", SBOM-8). Still owed: the run on the release build machine.
- 2026-11-17: Windows run: `document_describes_the_engine_its_crates_and_its_bundles` failed because its helper searched `Cargo.lock` for a block with `\n` line endings, and a Windows checkout with Git's default `core.autocrlf` has CRLF. The test now reads the lock with its line endings normalised; the tool itself reads the lock line by line with `str::lines`, which takes CRLF too, and was not affected. `cargo test -p anet-sbom --test sbom`: 5 passed.
