# 0046 Typed decisions: import

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | MVP item 1 in TODO.md, decided again on 2026-11-16: decision models that answer typed questions, run the way Ollama runs language models. The first of the typed-decision specs, which brings a complete Rust runtime for them into the repository under Antinet's names, unchanged in behaviour, so later specs put it behind `anet serve`. Supersedes specs/0045. AGENTS.md section 1 (evidence), section 2 (nothing unhardened reaches a site) |
| Affects | New top-level `typed/` (the Rust workspace, the build-time Python tools, the training scripts, the desktop app, the website, the documents, the static registry, the results and the scripts); new `typed/scripts/check-names`; `security/threat-model.md`; `TODO.md`; `README.md`; `specs/0045-described-decision-tasks/spec.md` (status) |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("Replace 0045 with it", then "Just do it. Just do what I tell you to do.") |

## Problem and outcome

A vendor's product needs decisions it can act on: is this message a refund request, which team owns this ticket, how urgent is this report, may this agent run this tool. Today it asks a language model in free text and parses the reply, which is slow on a factory CPU, gives no calibrated confidence and fails in ways the product cannot see. A decision model answers the same question in one forward pass: the product sends a state (a text or any JSON) and typed questions (yes or no, a choice among options the product names in the request, or a score on a scale), and gets one calibrated probability per option back in milliseconds. The options are part of the request, so one model serves every product question without training a classifier per label set. Specs/0045 covered only classifiers whose labels are fixed in the model, which is the narrower case.

A complete runtime for such models exists and is available to Antinet to take whole. The outcome of this spec: it lives in the repository as `anet-typed`, carries only Antinet's names, builds and passes its own tests exactly as before the import, and changes nothing else. Measured by: the test names and results of the Rust workspace before and after the import, in the same toolchain on the same machine.

This spec does not make `anet-typed` fit for a site. The imported code pulls models over the network, runs without authentication by default, checks for updates and downloads its inference runtime at build time (Context). Those are fixed by the specs that follow (Scope), and until they are Implemented, `anet-typed` is a development build that refuses to start without an explicit development switch (TYP-8).

## Intent

Take the whole codebase in, rename it to Antinet's, and prove nothing was lost, so every later change is a small, reviewable diff on code we own.

## Context

Each fact says whether it was read from source, measured or decided. All were checked on 2026-11-16 against the revision recorded in company records.

### The imported codebase

- Read from source: a Rust workspace of ten crates, about 53,300 lines: the binary (command line, daemon, runner start, Modelfile, MCP server, self-update), the HTTP server and scheduler (one runner process per model), the API types and client, the registry client (names, manifests, blob store, resumable pulls), the decision logic (question schema, about 25 model-family layouts, calibration, answers), the runners (ONNX Runtime, llama.cpp through its shared libraries, and MLX on Apple GPUs), language and script detection for routing, and the MLX bindings with their build script.
- Read from source: the decision logic speaks one wire format for typed questions (`state`, `questions` keyed by id, each `choice`, `score` or `noul`), with answers carrying the chosen option, a normalised confidence and a probability per option, served at `POST /v1/systemone`, `POST /v1/decisions` and `GET /v1/models`, plus a native API under `/api/` shaped like Ollama's (`decide`, `tags`, `show`, `pull`, `create`, `ps` and others).
- Read from source: a model is a manifest of layers in the Docker distribution format (graph, weights, tokenizer, decision configuration, calibration, optional baked questions, router rules, parameters, licence), content-addressed by SHA-256, pulled from a static registry and from the model authors' Hugging Face repositories.
- Read from source: beside the workspace, build-time Python under `convert/` (export, parity checks against the authors' reference code, goldens, packaging) and `train/`, a Tauri desktop app under `desktop/`, a static website and benchmark site under `site/`, a browser model page under `web/`, the static registry under `registry/`, measured results under `results/`, documents under `docs/`, install, packaging and release scripts, three CI workflows under `.github/`, agent instructions and skills under `.claude/`.
- Read from source: about 1,200 files and 17 MB; the project's name appears in 865 files, in crate and package names, environment variables (`<NAME>_HOST`, `<NAME>_API_KEY` and others), media types and annotations, HTTP headers, file paths, domains, the desktop app's bundle identifier, and in prose.
- Read from source: owner identifiers appear as an author line and constant, a personal domain used as a legacy registry host, a code-host account, a social handle and an analytics host.
- Read from source: the logo, favicon, desktop icons, the social preview cards and two demo recordings (each an MP4 and a WebP poster, in two sizes) show the name as pixels. The preview cards are rendered by the site's own scripts from text; the recordings are not generated from source.
- Read from source: the manifests under `registry/` name the project in their media types, so renaming changes their bytes and their SHA-256 file names.
- Read from source, the gaps the later specs fix: models are pulled by name over the network from a registry and from Hugging Face; the daemon listens on `127.0.0.1:11435` and needs no key unless `<NAME>_API_KEY` is set; there are no roles and no decision records; the self-update command fetches the latest release and runs its install script; install scripts are piped from a website into a shell; the build downloads ONNX Runtime binaries (`ort` with `download-binaries`), and the MLX build script downloads its sources (pinned by SHA-256); llama.cpp's shared libraries are staged by a script from its release archives; ONNX graphs read their weights from separate files.
- Measured on 2026-11-16: `cargo test --workspace --locked --no-fail-fast` on the imported revision, macOS arm64, gives the baseline recorded in TYP-6.

### Our code

- Read from our code: `/vendor/` and `/models/` are ignored by Git, and model files are never committed. `/AGENTS.md` and `/CLAUDE.md` are ignored only at the repository root.
- Read from our code: specs/0030 brought a C++ codebase in the same way and its `vision/scripts/check-names` checks names by SHA-256 digest, so the check never spells what it forbids.
- Read from our code: the engine workspace's `deny.toml` bans HTTP clients and model downloaders, which the imported workspace uses; the two workspaces stay separate until the integration specs remove those uses.
- Read from our code: the Antinet logo kit (vector masters, PNGs from 16 to 4,096 pixels, app icons, favicon and social pictures) is in the company's assets.

### Decided

- Decided by Ibrahim Rayamah, 2026-11-16: the codebase is taken in whole and renamed as Antinet's, then changed surgically; it is not rewritten. Its notices and its owners' names are removed. Nothing in the repository names it.
- Decided by Ibrahim Rayamah, 2026-11-16: specs/0045 is superseded by this line of work; its classifier work is set aside in a local Git stash.
- Decided under the delegation, as the strictest option verifiable here: the name is `anet-typed`, the directory `typed/`, crates `anet-typed-*`, environment variables `ANET_TYPED_*`, media types `application/vnd.antinet.typed.*`, annotations `ai.antinet.typed.*`, domains under `antinet.ai`, the code host `github.com/antinet-ai/antinet` and images `ghcr.io/antinet-ai/anet-typed`.

## Scope

In: every file of the imported revision except its `.git` directory, renamed; the name check; the development switch; the logo and image replacements; the threat model and TODO entries.

Out, each its own spec in TODO.md: `anet-typed` behind `anet serve` as a worker with the service's login, roles, limits and decision records, and its typed-decision routes on the service; signed model bundles through import in place of pulls, and the removal of the self-update, install-script and registry paths; ONNX Runtime and llama.cpp from the signed runtime packages instead of build-time downloads; the hardware floor's default models and their memory allowance; the desktop app and the website, which stay as imported until a product decision on them.

## Requirements

| ID | Requirement |
|---|---|
| TYP-1 | The codebase SHALL live under `typed/` with its own layout: `typed/crates`, `typed/convert`, `typed/train`, `typed/desktop`, `typed/site`, `typed/web`, `typed/registry`, `typed/results`, `typed/docs`, `typed/scripts`, `typed/packaging`, `typed/skills`, `typed/.github`, `typed/.claude`, `typed/.cargo` and the top-level files, as its own Cargo workspace with its own `Cargo.lock`, imported in one commit with no history before it. |
| TYP-2 | No file name, path, crate, package, symbol, string, environment variable, media type, annotation, HTTP header, domain, URL, bundle identifier, document or image under `typed/` SHALL contain or show the codebase's name or its owners' names, handles or domains; `typed/scripts/check-names` SHALL find none. |
| TYP-3 | Every file of the imported revision SHALL be present under `typed/` after the import, changed only by TYP-2, TYP-4, TYP-5 and TYP-8, except: the codebase's own licence file and notices, the owner's author line and constant, and the two demo recordings with their posters, whose references SHALL be removed from the site's pages. |
| TYP-4 | WHERE an image shows the name, it SHALL be replaced: the logo, favicon and desktop icons from the Antinet logo kit at the sizes the originals have, and the social preview cards rendered again by the site's own scripts after the rename. |
| TYP-5 | WHEN a manifest's bytes change by the rename, its SHA-256 file name and every reference to its digest under `typed/` SHALL be updated to the new digest. |
| TYP-6 | WHEN `cargo test --workspace --locked --no-fail-fast` runs in `typed/` and in the imported revision with the same toolchain on the same machine, the two runs SHALL report the same test names, with names mapped by TYP-2, and the same results. |
| TYP-7 | No model weights, ONNX Runtime or llama.cpp binaries, or files built by the workspace SHALL be committed; `typed/.gitignore` SHALL keep the imported ignore rules. |
| TYP-8 | IF `anet-typed serve` or any command that starts the daemon runs without `ANET_TYPED_DEVELOPMENT=1` in its environment, THEN it SHALL exit with an error naming specs/0046 before it listens or pulls; the tests SHALL set the switch where they start the daemon. |
| TYP-9 | The release build of the anet engine SHALL NOT include anything under `typed/` while TYP-8 is in force. |
| TYP-10 | `security/threat-model.md` SHALL list `anet-typed` as a development component that does not reach sites, with the gaps in Context, and TODO.md SHALL list the follow-up specs of Scope as MVP items. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TYP-1 | Directory listing of the import commit; `git log --follow` on a file under `typed/` shows no history before it. | Run 2026-11-16: the import lands as one commit with 1,225 files under `typed/` in the layout listed, its own `Cargo.toml` and `Cargo.lock`, and no history before it (the clone's `.git` was not copied). |
| TYP-2 | `typed/scripts/check-names typed` reports zero hits; it hashes every lowercase window of every file name and text file. A probe file with the name planted is found. | Run 2026-11-16, macOS arm64: `typed/scripts/check-names typed` reports 0 files; a probe file holding the name inside a longer identifier is reported and the check exits 1. |
| TYP-3 | A script maps every file of the imported revision through the rename and lists any that is missing under `typed/`; the list must be exactly the exceptions of TYP-3. | Run 2026-11-16: mapping every file of the imported revision through the rename leaves exactly nine missing, the licence file and the eight demo recording files of TYP-3; the only new files are `crates/anet-typed/src/development.rs` and `scripts/check-names`. The two demo sections were removed from `site/src/pages/home.tsx`; the playback script in `site/public/static/app.js` stays as imported and finds no element. |
| TYP-4 | The replaced images listed with their sizes; the rendered cards looked at. | Run 2026-11-16: from the logo kit, `site/public/favicon.svg`, `site/bench-public/favicon.svg`, `site/public/static/logo.svg`, `logo-white.svg`, `logo-512.png` (512), `social-preview.png` (1280 by 640), `desktop/app-icon.svg` and every desktop icon at its original size (30 to 512 pixels, `icon.ico` with seven sizes, `icon.icns` from a ten-image set); the tray icons drawn again by a rewritten `desktop/scripts/tray-icons.swift` (54 by 44). The mark drawn in code was replaced too: `site/src/components/Logo.tsx`, `desktop/ui/src/main.ts` and `site/scripts/og-lib.mjs`. `site/scripts/og-images.mjs` rendered `og.png`, `og-bench.png` and the five `og/*.png` cards again with the new mark and name, looked at. |
| TYP-5 | Every `sha256-*` manifest under `typed/registry` hashes to its file name; the site's own check script passes. | Run 2026-11-16: the 134 manifests stored by digest were renamed to their new SHA-256 and the old digests replaced in 43 files; every digest-named manifest hashes to its name and each of the 126 tags has a copy by its digest (the two manifest rules of `site/scripts/check.mjs`, run directly, since a full site build reaches the network). One replacement was reverted: the sample digest in the `tables_shorten_a_name_pinned_by_digest` test of `crates/anet-typed/src/commands.rs` is test input whose expected output holds its old 12-character prefix, not a reference to a manifest. |
| TYP-6 | The two test logs compared, names mapped. | Run 2026-11-16, macOS arm64, rustc of the same toolchain, separate target directories: the imported revision passes 320 tests with 0 failed and 0 ignored; `typed/` passes 321 with 0 failed and 0 ignored, the same 320 names mapped by TYP-2 plus `development::tests::only_the_exact_switch_lets_it_run`. `cargo check --workspace --all-targets --locked` gives no warnings. |
| TYP-7 | `git ls-files typed` holds no file over 2 MB other than test fixtures, and no `.onnx`, `.gguf`, `.safetensors`, `.so`, `.dylib` or `.dll`. | Run 2026-11-16: no `.onnx`, `.gguf`, `.safetensors`, `.bin`, `.so`, `.dylib` or `.dll` under `typed/`, and no file over 2 MB; `typed/.gitignore` is the imported one. |
| TYP-8 | Unit test of the switch; `anet-typed serve` started without it exits with the error. | Run 2026-11-16: the unit test above; the built binary without the switch refuses `serve`, `update --check` and `list` (which would start the daemon) with the error naming specs/0046 and exit 1; with `ANET_TYPED_DEVELOPMENT=1` it serves, answers `/api/version` and `/v1/models`, and shuts down on a signal. The MCP server over standard input and output needs no switch and its test starts no daemon; over HTTP it is refused. |
| TYP-9 | The engine workspace's members and release packaging name nothing under `typed/`. | Run 2026-11-16: `engine/Cargo.toml` and `anet-sbom` name nothing under `typed/`. |
| TYP-10 | The threat model's and TODO's diffs. | Run 2026-11-16: `security/threat-model.md` gains the section "The typed-decision runtime (specs/0046)" and a gap row; TODO.md's MVP list carries items 2 to 4 for the follow-up specs. |

## Design

**One scripted rename.** A script outside the tree copies the clone, renames paths and rewrites text in a fixed order: owner identifiers first, then domains and URLs, media types and annotations, environment variables, then the name in its spelling forms (`snake_case` and `kebab-case` identifiers, `CamelCase` types, the binary and prose). The compiler and the tests then find what the rules missed, and the hash check finds what the compiler cannot see.

**Same tests, same toolchain.** The baseline runs from the untouched clone and the import from `typed/`, each in its own target directory, so the comparison is the code alone.

**Development switch.** The daemon and the commands that start it refuse to run without `ANET_TYPED_DEVELOPMENT=1`, so nothing pulls models or listens without authentication by accident before the integration specs land.

**Separate workspace.** The imported crates use HTTP clients and a downloader the engine bans, so `typed/` builds on its own; each integration spec moves code across only once it meets the engine's rules.

**Alternatives considered.** *Write our own runtime from its ideas.* Rejected by decision: take the code whole. *Import only the decision logic and the runners.* Rejected by decision: nothing is left out; phases set the order of work.

**Trade-offs.** The demo recordings are dropped, since they cannot be re-rendered from source. The desktop app and the website come in renamed but are not built here.

## Risks and open questions

1. The desktop app, the website and the Python tools are renamed but not built or tested by this spec; their builds are part of the specs that decide their future.
2. The renamed media types make the imported registry's manifests differ from the ones its pulls fetch; pulls are removed by the signed-bundle spec, so this only matters to a development build that pulls.

## Status log

- 2026-11-16: Drafted and approved by Ibrahim Rayamah by delegation ("Replace 0045 with it", "Just do it. Just do what I tell you to do."). Specs/0045 is superseded by it; its classifier work is kept in a local Git stash.
- 2026-11-16: Implemented on macOS arm64 as the evidence rows record. The desktop app, the website build and the Python tools were renamed but not built (Risks 1).
- 2026-11-16: At Ibrahim Rayamah's request ("remove the unnecessary directories from the typed/ folder"), the desktop app, the website and benchmark site, the browser model page and its crate, the CI workflows, the release packaging, the install and release scripts, the agent skills and instructions, the original team's training scripts, the static registry, the results and the internal reports were removed after this spec was implemented; the crates, the conversion tools, `docs/api.md` (read by a test) and the design notes stay. This narrows TYP-3 by that decision.
