# 0113 Microcontroller tier: Antinet Codon Beta, chat on the ESP32-S3

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-1, HWC-2, HWC-3, HWC-4, HWC-8 and HWC-11 for the LLM-S cell of the ESP32-S3 row; TODO.md "Espressif ESP32-S3" |
| Affects | specs/0080's matrix and its `AGENTS.md` copy (the ESP32-S3 row's LLM-S cell), new `micro/targets/esp32s3/chat/` (the imported chat runtime and its firmware), `micro/third-party.lock` (the chat model file), `micro/src/link/` (chat requests), `micro/scripts/run-esp32s3-suite`, new fuzz targets in `micro/fuzz/`, `engine/crates/anet-micro-link` (a `chat` command), `micro/scripts/name-digests.json`, `security/threat-model.md`, `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-27 ("update the spec with codon beta and build it") |

## Problem and outcome

A person standing at a machine with an ESP32-S3 node has no way to ask it anything in words: the node answers only with scores. specs/0112 marked language models ✗ on this chip because useful ones need hundreds of megabytes. A 54-million-parameter chat model squeezed to 2 bits now runs on the same class of board (16 MB flash, 8 MB octal PSRAM) at a few tokens a second. It handles greetings and small talk; its facts are unreliable.

Outcome:
- Antinet ships a chat firmware for the ESP32-S3 in `micro/targets/esp32s3/chat/`. Someone at the host types a message with `anet-micro-link chat` and the board's reply streams back, generated entirely on the chip.
- The chat model is signed and verified like every other device model, and every reply leaves a record.
- Antinet Codon Beta (54M parameters, 2-bit) is the first model of Antinet's genetics-named family, and the matrix's LLM-S cell for the ESP32-S3 becomes "◐ Codon Beta 54M, 2-bit, small talk", with its limits written down.

## Intent

Run a small chat model on the ESP32-S3 under Antinet's signing, records and link, from a pinned source, with its limits stated plainly.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-27:**
  - Bring the ESP32-S3 chat project into Antinet, under the ESP32-S3 target in a `chat/` folder, and host the model on Hugging Face.
  - **Model naming.** Antinet's own models are named after genetics, ranked by its natural scale and mapped to hardware tiers: Codon (microcontroller), Gene (edge box or NPU), Helix (PC floor), Chromosome (GPU workstation), Genome (rack). A site's own tuned variant of a model is its *allele*; a model's chain of signed versions is its *lineage*. A name always appears with the brand ("Antinet Codon"), so another company using the same word does not matter.
  - **This model is Antinet Codon Beta**: exact version `1.0.0-beta.1` (`beta.2` and so on for fixes, `1.0.0` when it meets a quality bar Antinet sets), Hugging Face repository `Antinet/codon-beta` (huggingface.co/Antinet/codon-beta) with versions as tags, file `antinet-codon-1.0.0-beta.1-54m-2bit.bin`. The spoken name carries no size; the file name and model card carry size (54M parameters) and precision (2-bit).
- **Read from source, 2026-11-27** (`github.com/ViezeVingertjes/esp32s3-chat-llm`, commit `880b2d86662e251460691b8d09eea688782eec11`, the repository's only commit, dated 2026-11-15; its README calls it "a snapshot, not a maintained project"):
  - **Runtime** (`runtime/`, about 2,000 lines of C): a transformer runtime with 2-bit, ternary, int8 and f32 weight kernels, a tokenizer and a chat loop. Decoding is greedy (the highest logit, the lowest id on ties), so a prompt always gives the same reply. It builds on a host with plain C kernels; Xtensa paths are behind `__XTENSA__`.
  - **Model file format:** a header with magic `ELLM`, a tensor table and a payload, with a CRC-32 over the whole image and an FNV-1a fingerprint over the payload. The loader checks the CRC, every shape against fixed limits, every tensor's offsets against the file and the tokenizer blob's frame before any weight is read.
  - **Model:** `model/model-cp-chat-512.ellm`, 13.8 MB, SHA-256 `fbbbad2d501a141888368de6262d61dade60ea9e3104d7db43727937c3f10c6c`. 20 layers, width 576, feed-forward 768, 8 query heads sharing 1 key-value head, a 24,576-token vocabulary, 512-token context, distilled from SmolLM2-135M-Instruct, 54M stored parameters at 2 bits. The tool that writes the format (`ellm_py/pack.py`) is not in the repository, so the file cannot be rebuilt from source.
  - **Firmware** (`firmware/`): ESP-IDF v6.1, a partition table with a 1.5 MB app and a 14.4 MB model partition (all 16 MB of flash), the core layers copied into PSRAM and the embedding read from flash, matrix work split over both cores, the task watchdog switched off, and a status-display component for one Waveshare board.
  - **Measured by the author:** about 2.6 tokens/s at the start of a chat, 2.1 at the end of the 512-token context, first reply byte after 3 to 6 s. "Capital of Germany?" gives "Berlin"; "largest planet?" gives "Earth". IFEval 20.8 against the teacher's 29.9.
- **From specs/0112:** the ESP32-S3 link (frames, signed slots, records), `anet-micro-link`, the build image and `run-esp32s3-suite` exist and run on the board at hand (ESP32-S3R8, N16R8).
- **Flash budget:** 16 MB holds one 13.8 MB chat model beside a 1.5 MB app, not two, and not the decision firmware's two 6 MB slots. Chat is therefore its own firmware image, flashed instead of the decision firmware.

## Scope

In scope:
- The runtime and chat firmware imported into `micro/targets/esp32s3/chat/`, renamed as Antinet's; the status-display component left out.
- The model file pinned by SHA-256 and fetched by the build machine.
- A signed chat model, verified at upload and at every start.
- Chat over the link's frames, with streamed reply text and a record per reply.
- `anet-micro-link chat`.
- The task watchdog on each generation step.
- Host builds of the runtime for a parity test and fuzz targets.

Out of scope:
- Training or converting chat models (the format's writer is not published).
- A chat model and decision models on one board at the same time (flash, see Context).
- Wiring chat records into `anet`'s log (specs/0073).
- Publishing the Hugging Face mirror `Antinet/codon-beta` (huggingface.co/Antinet/codon-beta): that is a publication Ibrahim Rayamah makes from Antinet's account (ES3C-2 takes its URL once it exists).

## Requirements

| ID | Requirement |
|---|---|
| ES3C-1 | The ESP32-S3 row of specs/0080 and `AGENTS.md` SHALL show LLM-S as "◐ Codon Beta 54M, 2-bit, small talk", and specs/0080's status log SHALL record the limits with figures: 54M parameters at 2 bits, 512-token context, about 2.6 tokens/s, unreliable facts, and one model filling the board's flash. "Antinet today" SHALL change only under HWC-3. |
| ES3C-2 | `micro/third-party.lock` SHALL pin Antinet Codon Beta (`1.0.0-beta.1`) by SHA-256 `fbbbad2d…`, fetched from the source repository at commit `880b2d8` and installed as `antinet-codon-1.0.0-beta.1-54m-2bit.bin`. WHERE the Antinet mirror `Antinet/codon-beta` (huggingface.co/Antinet/codon-beta) is published, the lock SHALL name it as the first URL and the source repository as the second, both under the same SHA-256. A model card beside the build scripts SHALL state the name, version, SHA-256, size, precision, source and limits. The model file SHALL NOT be committed to the repository. |
| ES3C-3 | `micro/targets/esp32s3/chat/` SHALL hold the runtime and firmware of commit `880b2d8`, renamed so that `check-names` finds no name of the project, with the status-display component left out. The import commit SHALL change only names; every later edit SHALL be its own commit. The model file's own magic strings (`ELLM`, `ETOK`) stay, as strings a model file carries. |
| ES3C-4 | The chat firmware SHALL accept a chat model only if its Ed25519 signature (specs/0105 N6-3's message, made by `anet-sign micro-model`) verifies under the device key built into the image, at upload and at every start, before the runtime reads any byte of it. IF it does not verify, THEN the firmware SHALL serve no chat and SHALL say so to every request. |
| ES3C-5 | The chat firmware SHALL take requests only as frames of specs/0112 ES3-8, adding a chat request (the user's text, at most 1,024 bytes) and a reset request (a new conversation). The reply SHALL stream as answer parts carrying complete UTF-8 text, followed by a final answer holding the reply record. A chat request with no model served, with text over the limit, or that cannot fit the context even after earlier turns are dropped SHALL be refused with an error frame. |
| ES3C-6 | WHEN a reply ends, the firmware SHALL send a record holding the target, the model's SHA-256, the prompt and reply token counts, the tokens per second, the context used, the earlier turns dropped, and why the reply ended (end of turn, 256-token limit, full context or a stop request). |
| ES3C-7 | The task watchdog SHALL watch the generation task during every step, with a bound set at build time (default 30 s per step). IF a step runs past it, THEN the board SHALL restart, and the next start's information SHALL name the watchdog. |
| ES3C-8 | Because one chat model fills the flash, the board SHALL keep no earlier chat model. Every earlier signed version stays in `anet`'s model store, and rollback is an upload of that version. The firmware SHALL write a new model only after the upload's signature header is accepted, and SHALL serve nothing (rather than a part-written model) when an upload stops partway. |
| ES3C-9 | The chat image SHALL link no radio or network code (specs/0112 ES3-5's check). |
| ES3C-10 | A host build of the runtime SHALL give, for 10 fixed prompts, the same reply token for token as the board. |
| ES3C-11 | libFuzzer targets SHALL pass arbitrary bytes to the model file loader, to the tokenizer's encoding of user text and to the chat requests over frames, on Linux or macOS with AddressSanitizer and UndefinedBehaviorSanitizer. |
| ES3C-12 | `anet-micro-link chat --port <path>` SHALL send each line typed as a chat request, print the reply as it streams and print the record after it; `--reset` starts a new conversation. |
| ES3C-13 | `security/threat-model.md` SHALL list the chat model as a signed device model, user text as input from outside, and the replies as unreliable output that only advises; `docs/micro-esp32s3.md` SHALL state the model's limits and that its facts are unreliable. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| ES3C-1 | Review of specs/0080, `AGENTS.md` and TODO.md. | Done 2026-11-28 (`dc787c10`): the ESP32-S3 row's LLM-S cell reads "◐ Codon Beta 54M, 2-bit, small talk" in specs/0080 and `AGENTS.md`; specs/0080's status log records the limits with figures; "Antinet today" changed after the board run below (HWC-3). |
| ES3C-2 | `fetch-third-party --item esp32s3-chat-model` installs the file with the pinned SHA-256; a changed hash is refused; `git ls-files` holds no `.ellm`. | Done 2026-11-28 (`e0de20a1`): `fetch-third-party --item antinet-codon` installed the file with SHA-256 `fbbbad2d…` (fetched directly; through the sandbox's proxy the download came back cut short twice and was refused by its SHA-256); a lock with one hash digit changed was refused; `git ls-files` holds no model file. Model card `micro/targets/esp32s3/chat/model-card.md`. Mirror: Ibrahim Rayamah uploaded the file to `Antinet/codon-beta` (commit `54fa3d1dfaef6b1cf2e647aed4b60f29c89f168d`); Hugging Face reports SHA-256 `fbbbad2d…` and 14,488,320 bytes, and the lock names that commit's URL first and the source repository second; `fetch-third-party --item antinet-codon` then downloaded from the mirror and installed the file with the pinned SHA-256. |
| ES3C-3 | The import commit's diff; `check-names` over `micro/`; the image builds without the display component. | Done: the import commit `c1e27570` changes only names; later edits are their own commits (`ce9a4edf`, `658425c8`, `22091e4c`). `vision/scripts/check-names --names micro/scripts/name-digests.json` over `micro/targets`, `micro/src`, `micro/fuzz`, `micro/scripts` and `engine/crates/anet-micro-link`: 0 files. The chat image builds without the display component (`run-esp32s3-suite --chat`). |
| ES3C-4 | On the board: a signed model is served; an unsigned model, a model with one byte changed and a model signed by another key are refused, and the board then serves no chat. | In part. Host (`anet_chat_tests`, 8 of 8): a stored model unsigned, with one byte changed or signed by another key is refused at start and over an upload, every message is then answered with why, and a restart after a refused upload serves nothing. Board, 2026-11-28: the signed model was served after upload (SHA-256 `fbbbad2d…`, 19.6 s to verify and load) and after each restart of the step-4 flashes. The board's refusals (step 5 and 7 of `check-esp32s3-chat`) are owed: the board became unreachable at step 4 (ES3C-7). |
| ES3C-5, ES3C-6 | On the board through `anet-micro-link`: replies stream, each ends with a record; an over-long message, a chat with no model and a damaged frame are refused. | Done on the board 2026-11-28 (`check-esp32s3-chat` steps 1 to 3 and the parity run): replies stream as parts and end with a record holding target, kernels, model SHA-256, prompt and reply tokens, both times, tokens/s, context used and size, turns dropped, the end and the history FNV-1a; a 1,025-byte message, an empty one, 1,024 digits that cannot fit the context and a damaged frame are refused (codes 4, 4, 4, 1), and so are an inference and a rollback (3, 9); a chat with no model is refused on the host (code 9 with the reason). Ends seen on the board: end of turn, 256-token limit, stop request. |
| ES3C-7 | On the board: a build with a 1 ms step bound restarts and names the watchdog. | Owed, with a finding. The board run of a build with a 1 ms step bound tripped during a reply, but the board did not come back: no bytes on the port and no answer to esptool's resets over USB (`default-reset`, `usb-reset`, `no-reset`), so the restart naming the watchdog is not shown. Recorded in TODO.md and the threat model; the board needs BOOT and RESET pressed by hand. |
| ES3C-8 | On the board: an upload stopped halfway leaves the board serving nothing and saying so; uploading the earlier signed version serves it again. | In part. Host (`anet_chat_tests`): an upload stopped after two chunks serves nothing, says an upload is in progress, and after a restart says no model was uploaded; uploading the signed version again serves it; a failed state write at the end serves nothing after a restart. On the board the first upload (1 min 48 s for 14,488,320 bytes) went through; the stopped upload and the upload again are owed with ES3C-7's recovery. |
| ES3C-9 | `check-esp32s3-radio` over the chat image. | Done: `check-esp32s3-radio` over the chat image, 1,710 symbols, none from a radio or network stack. |
| ES3C-10 | The host build and the board on the same 10 prompts. | Done 2026-11-28: the 10 prompts of `micro/targets/esp32s3/chat/tests/parity-prompts.txt`, each in a new conversation, gave the same reply bytes, token counts, ends and history FNV-1a on the board (`anet-micro-link chat --json`) and on the host (`anet-chat-host`): 10 of 10. Board speed 2.32 to 2.50 tokens/s, first text after 3.0 to 5.2 s. The two quantizer fixes found by fuzzing (`22091e4c`) change only non-finite and tiny-range activations; the host build after them still matches the board's recorded replies 10 of 10. |
| ES3C-11 | The three fuzz targets, with time and executions recorded. | Done 2026-11-28 with Homebrew clang 23, AddressSanitizer and UndefinedBehaviorSanitizer on macOS arm64, 30 minutes each: tokenizer 18,372,931 runs clean; chat link 1,428 runs clean (each run verifies the 14 MB model); loader 490,904,263 runs clean from a truncated seed (coverage 61), then from small valid model files (`micro/fuzz/make-chat-loader-seeds`) two findings, both an int8 conversion of NaN in the quantizer (a non-finite activation; a tiny range whose reciprocal overflowed), fixed in `22091e4c`, after which 12,019,741 runs were clean (coverage 357). Both findings and the seeds run as ctest regressions (`anet_micro_fuzz_chat_*_regression`, passing). |
| ES3C-12 | A session recorded through `anet-micro-link chat`. | Done 2026-11-28: `anet-micro-link chat` on the board: the parity run (`--json`, `/reset` between messages), step 1 of `check-esp32s3-chat`, and step 3, where Enter pressed at a terminal stopped a reply after 2 tokens and its record said so. `put --kind chat` uploaded the model. Unit tests: 15 of 15 in `anet-micro-link`, clippy clean. |
| ES3C-13 | Review. | Done (`dc787c10`): `security/threat-model.md` has rows for the signed chat model, user text as input from outside, replies as unreliable advice and the step watchdog (with the finding); `docs/micro-esp32s3.md` states the model's limits and that its facts are unreliable. |

## Design

**One clone, under the ESP32-S3 target.** The chat project is the specialist for language models on this chip class, so it is cloned and renamed as Antinet's (HWC-11, "adapt open source first"), not rewritten. It lives in `micro/targets/esp32s3/chat/` as asked, beside the decision firmware it does not share a flash image with. Its runtime is kept apart from the decision runtime in `micro/runtime/`: they share no kernels and serve different model formats.

**The link, not the project's line protocol.** The project speaks text lines over the serial port. Antinet's devices speak the frames of specs/0112, which bound every request, refuse damage and carry records, so chat becomes two more request types on the same link, and the reply streams as answer parts. `anet-micro-link` is the one host tool.

**The model from a pinned source.** The 13.8 MB file is fetched by the build machine and checked by SHA-256, like every third-party item, and never committed. A Hugging Face repository of Antinet's is the natural durable home, since the source is an unmaintained snapshot; publishing it is Ibrahim Rayamah's action, and the lock lists it first once it exists. A site never fetches anything: the signed file reaches the board over the link from the host.

**One slot, rollback through the store.** Two copies of the model do not fit, so the board keeps one, and an earlier version comes back by uploading it from `anet`'s store, where every signed version is kept (HWC-4). An upload marks the slot empty before it writes, so a stopped upload never leaves a part-written model served.

**Watchdog on, both cores kept.** The project switched the task watchdog off. Here it watches each generation step, which takes well under a second, so a step that never ends restarts the board. Both cores stay in use for generation, since the chat image runs nothing else.

**Alternatives considered:**
- *TinyTalk 2 (8M parameters).* Rejected: kindergarten-level answers only.
- *Story models (260K to 28.9M parameters).* Rejected: they continue text and cannot hold a conversation.
- *Cactus Needle.* Rejected for this chip: tool calling and extraction only, no chat, and no bare-metal runtime.
- *Chat and decision models in one image.* Rejected: the flash holds one or the other.

**Reversible:** the chat image is a folder and a flash image; the decision firmware flashes back in one command.

## Risks and open questions

- **Quality:** the model's facts are unreliable and it often drifts or refuses. It is for small talk at a machine, not for answers anyone acts on.
- **Provenance:** the format's writer is not published, so the model cannot be rebuilt or retrained here; a fix to it depends on the source.
- **Host parity:** greedy decoding on Xtensa kernels and on plain C may part on a near-tie between two logits; ES3C-10 will show whether they do.
- **Hugging Face mirror:** `Antinet/codon-beta` (huggingface.co/Antinet/codon-beta) holds the model file since 2026-11-28 (commit `54fa3d1`).
- **The name on a borrowed model:** Codon Beta is distilled by a third party and its facts are unreliable; the Beta label and the model card say so, and `1.0.0` waits for a model Antinet has tested against its own bar.

## Status log

- 2026-11-27: Drafted after reading the source at commit `880b2d8`, at Ibrahim Rayamah's request.
- 2026-11-27: Ibrahim Rayamah chose the genetics naming and the name Antinet Codon Beta (`1.0.0-beta.1`), and approved the spec.
- 2026-11-27: Ibrahim Rayamah created the Hugging Face repository as `Antinet/codon` (not `antinet-ai/codon`); the spec names it. At creation it held only a README, without the model file.
- 2026-11-28: Built and run on the board (commits `ce9a4edf` to `693c0f45`). Not yet Implemented: ES3C-4's and ES3C-8's board refusals and ES3C-7's watchdog restart are owed, the last with a finding (the board did not come back after a 1 ms watchdog trip and needs BOOT and RESET by hand); see TODO.md.
- 2026-11-28: Ibrahim Rayamah renamed the Hugging Face repository to `Antinet/codon-beta` and uploaded the model file; the spec and the lock name it.
