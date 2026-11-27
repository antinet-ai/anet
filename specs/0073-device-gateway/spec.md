# 0073 The device gateway: models on boards plugged in over USB, run through `anet`

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0069's planned 0073 (the device gateway), for boards plugged into the site's machine over USB; specs/0080 HWC-11 ("one service, one model store, one log"); specs/0113 Out of scope ("wiring chat records into `anet`'s log") |
| Affects | `engine/crates/anet-serve` (a board host for chat models), `engine/crates/anet-cli` (`anet import --role micro-chat`, `anet board key`), `engine/crates/anet-trust` (the `micro-chat` role, the site key's device key), `engine/crates/anet-records` (board replies), `engine/crates/anet-micro-link` (used by the service; fuzz targets for its decoders; the prompt part), `micro/targets/esp32s3/chat/link` (the prompt part, DGW-13), `security/threat-model.md`, `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-28 ("Approve as drafted") |

## Problem and outcome

Today a person who wants to talk to Antinet Codon on an ESP32-S3 uses a different tool, with different steps, from the person talking to a model on the site's PC: they sign the model by hand with `anet-sign` and a key file, upload it with `anet-micro-link put`, then chat with `anet-micro-link chat`. The board's records stay in that terminal, outside `anet`'s log, and an earlier version comes back only by hand. Ibrahim Rayamah asked for one command, as short as Ollama's (2026-11-28).

Outcome:
- On a machine running `anet` with an ESP32-S3 chat board plugged in, `anet run codon` chats with Codon on the board, as `anet run <model>` does with a model on the PC. The model comes from `anet`'s store, signed with the site key, and reaches the board only if the board does not already hold that exact version.
- Every reply from the board is recorded in `anet`'s records with the model's digest and version, and every upload in the security log.
- The OpenAI and Anthropic compatible routes reach the board model by name, like any other model.

## Intent

Make a board plugged in over USB one more place `anet` runs a model, under the same store, signing, access control and records as the site's PC.

## Context

- **Read from source, 2026-11-28** (an exploration of `engine/crates`):
  - `anet run <model> [prompt]` keeps the conversation in the CLI, sends the whole history on every turn as `POST /v1/chat/completions` over the local socket, and prints the streamed reply (`anet-cli/src/main.rs:1171-1268`). Every model that answers through the engine's `ChatModel` trait is reachable from `anet run`, `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (`anet-serve/src/engine.rs:283-311`, `api/mod.rs:725-768`).
  - The catalogue names a model by its entry file's stem and keeps only language-model roles (`engine.rs:632-649`, `:882`). Where a model runs is chosen from its entry's extension (`.hef` the NPU card, `.xml` and `.q4nx` workers, anything else the engine) (`engine.rs:61-67`, `:778`; `lm_worker.rs:32-38`).
  - The site key may sign only explanation, embedding, typed-decision and transcription models (`anet-serve/src/service.rs:107-118`). Imports never go below the highest version already imported for the same role, kind and signer (`anet-trust/src/store.rs:588-610`).
  - `Chat` is permitted to Operators; loading a model not yet loaded needs `LoadModel`, which Operators do not have (`anet-trust/src/access/base.cedar:13-63`).
  - Chat answers are recorded nowhere today; `anet-records` holds decisions, operator actions and explanations in a closed set of record kinds (`anet-records/src/records.rs:14-98`, `:200`).
  - Nothing in `anet-serve` touches serial ports or USB. `anet-micro-link` finds the one ESP32-S3 by its USB IDs, uploads, chats and decodes records (`anet-micro-link/src/lib.rs:236-276`, `chat.rs:148-218`). The microcontroller signature is Ed25519 over a fixed domain string and the model's SHA-512, made with the Ed25519 half of a signer's key (`anet-trust/src/micro_model.rs`).
- **From specs/0113 (Implemented):** the chat firmware keeps one model and one conversation; it takes one user message (1 to 1,024 bytes) a request and holds the history itself; a fixed system prompt; replies stream with a record at the end; an upload of Codon Beta takes about 1 min 48 s and the board then takes about 20 s to verify and load it; any byte from the host stops a reply.
- **Air-gapped design point:** `anet` never fetches a model. The model reaches the store through `anet import`, as every model does.

## Scope

In scope:
- Chat models on ESP32-S3 chat boards plugged into the machine that runs `anet`, over USB.
- Importing such a model into the store, signed with the site key, under the new role `micro-chat`.
- Running it by name through `anet run`, `/v1/chat/completions`, `/v1/messages` and `/v1/responses`.
- Uploading it to the board when the board does not hold that version, and serving an earlier version again by running it.
- Records of every reply and security-log events for every upload and refusal.
- The site's device key, for building the board firmware.

Out of scope:
- Decision models on boards (the decision firmware of specs/0112) through `anet`: a later spec, on the same gateway.
- Boards reached over a network. The boards have no radio (specs/0112 ES3-5); a network board needs encrypted links and per-device keys of its own.
- Several boards on one machine at the same time (see Risks).
- Building or flashing firmware from `anet`.

## Requirements

| ID | Requirement |
|---|---|
| DGW-1 | `anet import <file> --name <name> --version <version> --role micro-chat` SHALL store a chat model for a board in `anet`'s store, signed with the site key, under the role `micro-chat`, together with the model's device signature (specs/0105's Ed25519 signature, made with the site key's Ed25519 half) as a file of the same bundle; the site key SHALL be allowed to sign that role. |
| DGW-2 | `anet board key <file>` SHALL write the site key's 32-byte device key (the Ed25519 public half), the key the board firmware is built with. |
| DGW-3 | The engine's catalogue SHALL list a `micro-chat` model by its name, as running on a board, beside the PC's models (`anet list`, `/v1/models`). |
| DGW-4 | WHEN a chat request names a `micro-chat` model, the service SHALL find the one ESP32-S3 board plugged in over USB by its USB IDs, or the port named in its settings. IF none or several are found, THEN it SHALL refuse the request and say which. |
| DGW-5 | WHEN the board does not hold the requested model (its SHA-256 differs) and the caller may load models, the service SHALL upload the model with the device signature its bundle carries, and serve the request once the board has verified and loaded it. IF the caller may not load models, THEN the request SHALL be refused, as for any model not loaded. |
| DGW-6 | The service SHALL serve a request whose messages are the board's current conversation plus one new user message by sending that message alone, and a request holding one user message by starting a new conversation on the board first. IF a request's messages fit neither, or its system prompt is not the board's, THEN it SHALL be refused with an error naming why, and the board's conversation SHALL be left as it was. |
| DGW-7 | The reply SHALL stream to the caller as the board writes it. WHEN the caller goes away or stops the reply, the service SHALL stop the board's reply. |
| DGW-13 | The chat firmware SHALL send, once per reply and before its first text part (or its record, for a reply with no text), an answer part of kind 2 holding the prompt's token count and the context used (u32 each), so the service reports the prompt's tokens when the reply starts streaming, as for every other model. `anet-micro-link` SHALL decode it. |
| DGW-8 | WHEN a board reply ends, the service SHALL record it in `anet`'s records with the time, the model's name, version and digest, the board's target and kernels, the prompt and reply token counts, the tokens per second, the context used and why the reply ended. The message and the reply text SHALL NOT be recorded. |
| DGW-9 | The service SHALL log in the security log every upload to a board (who, which model and version, the result) and every request refused by DGW-4, DGW-5 or DGW-6. |
| DGW-10 | One board SHALL serve one request at a time; a second request while one runs SHALL wait or be refused as the engine's other single-model runtimes do. |
| DGW-11 | The decoders of the board's frames and records in `anet-micro-link` SHALL run under a fuzz target with sanitizers, since the service reads bytes a board sends. |
| DGW-12 | `security/threat-model.md` SHALL list the USB link as a trust boundary of the service and the board's records as input from outside; `docs/micro-esp32s3.md` SHALL show `anet run` as the way to chat. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| DGW-1, DGW-2 | Tests in `anet-cli` and `anet-trust`: the import signs with the site key under `micro-chat`; a lower version is refused; the device key written verifies a signature the service makes. | Done 2026-11-28. `anet-serve` unit test: a board model is staged as `<name>.bin` and takes no projector. On a test site on the Mac (`anet setup`, an Engineer added with `anet-access`): `anet import antinet-codon-1.0.0-beta.1-54m-2bit.bin --name codon --version 1 --role micro-chat` stored bundle `4b1d13fc…` with its `device.sig`; `anet board key` wrote a 32-byte key whose SHA-256 is the site key's Ed25519 key id (`54fd67f3…`); the chat firmware built with it refused the model signed by the old test key and served the site-signed one. The micro signing itself is `anet-trust`'s, checked against an independent Ed25519 in specs/0105. |
| DGW-3 | A service test: `anet list` and `/v1/models` show the board model. | Done 2026-11-28: `anet list` on the test site showed `codon v1 site 14 MB 0 MB reserved`. |
| DGW-4 to DGW-7, DGW-10 | Service tests against `anet-micro-link`'s scripted device: a new conversation, a follow-on message, a mismatched history and a foreign system prompt refused, a stopped reply, an upload when the digest differs, an Operator refused an upload, none and several boards. Then on the ESP32-S3R8 board: `anet run codon` uploads once, chats, and a second `anet run codon` starts at once; running an earlier version uploads it. | Done 2026-11-28. Unit tests: `plan_turn` (a new conversation, the owner's continuation, another owner, a history the board never saw, a model the board no longer serves; 4 tests in `anet-serve`) and `pick_board` (one board among other ports and macOS's double listing, none, several; `anet-micro-link`). On the ESP32-S3R8 board through `anet serve` with no board option (found by its USB IDs): the first `anet run codon` uploaded the model and replied (2 min 30 s in all, security log `uploaded: true`); the next started at once; after a service restart the board already held it (`uploaded: false`); a two-turn `anet run` continued the board's conversation; over `/v1/chat/completions` a system prompt and a history the board never saw were refused with 400, and `max_tokens: 8` stopped the reply after 8 tokens with 20 prompt tokens reported; an Operator was refused while the model was not loaded (403, `LoadModel`) and chatted once an Engineer had loaded it; two requests sent 0.8 s apart were both answered, the second after the first. Not shown: an earlier version with other bytes uploading (only one chat model exists; TODO.md), and a caller that goes away mid-reply (the same stop as the token limit). |
| DGW-8, DGW-9 | Service tests read the records and the security log after a reply, an upload and each refusal; the board run's records are checked too. | Done 2026-11-28 on the board: four replies read back through `/v1/records` as `board_reply` records with the model's name, version and digest, target, kernels, token counts, tokens/s, context used and size and the end, and no message or reply text; the security log held the load (`model_loaded` with the principal, device and `uploaded`) and both refusals (`request_refused` with the reason). |
| DGW-11 | The fuzz target's run, with time and executions recorded. | Done 2026-11-28: `engine/crates/anet-micro-link/fuzz` target `board_answers` (every record decoder, the frame parser, and `device_info`, `chat` and `chat_reset` over a board whose answers are the input), nightly cargo-fuzz with AddressSanitizer on macOS arm64, seeded with a valid information record and a whole streamed reply: 54,877,001 runs in 901 s, no finding, coverage 1,249. |
| DGW-13 | The chat link tests (host) and `anet-micro-link`'s tests: the part arrives once, before the first text; the board's parity run still gives 10 of 10. | Done 2026-11-28: the chat tests (host, 8 of 8) check the prompt part comes once, before the text, and agrees with the record; `anet-micro-link` decodes it and refuses text before it (17 of 17); the board reflashed with it gave the host's replies 10 of 10; through `anet` the API reported the board's prompt tokens. |
| DGW-12 | Review. | Done (`e0c14f5a`): `security/threat-model.md` has rows for the USB link as a trust boundary, uploads and signing, and the board's records; `docs/micro-esp32s3.md` shows `anet run codon` first. |

## Design

**A board is one more place a model runs.** The engine already picks where a model runs from what it is (the NPU card, the Intel and AMD workers, the engine itself). A `micro-chat` model runs on a board: a `BoardChatModel` implements the engine's `ChatModel` like the NPU card's does, so `anet run`, the three API routes, access control and streaming need no change. The role, not the file extension, marks it, since the board's file has no telling extension.

**Signed by the site, verified by the board.** The store holds the model under the site key like every imported model. The board checks a different signature (Ed25519 over the domain string and SHA-512), which `anet import` makes with the site key's Ed25519 half and stores in the bundle beside the model, so the bundle's own signature covers it. The site key is used only at import, by someone allowed to import; an upload needs only the right to load a model, as a load on the PC does. `anet board key` writes that half's public key for the firmware build, so a site's boards accept only what its own `anet` signed.

**The conversation lives on the board.** The board holds the history and takes one message at a time, while `anet run` and API callers send the whole history every turn. The service keeps the board's conversation as the list of messages it has served and accepts a request only when it extends that list by one user message, or starts over with one. Anything else is refused rather than answered with a context the caller did not send, since the board cannot be given an earlier reply to rebuild from.

**Upload on first run.** Like Ollama loading a model on first use, `anet run codon` uploads the model when the board holds another version, with progress shown, and later runs start at once. Running an earlier version from the store uploads it, which is how a board rolls back (specs/0113 ES3C-8). Operators cannot trigger an upload, as they cannot load a model on the PC.

**In the service process, not a worker.** The link is a serial port and a strict decoder of small frames; the work runs on the board, which is itself the capped engine. The decoders are fuzzed (DGW-11). A worker process can wrap the link later if the threat model asks for it (reversible).

**Alternatives considered:**
- *Rename `anet-micro-link` to a shorter name.* Rejected: a second tool beside `anet`, with its own signing and no records; it stays as the factory and development tool.
- *Replay the history onto the board on a mismatch.* Rejected for now: the board can only regenerate earlier replies, not take them as given, so replay would change what the caller saw. A firmware request that appends a given turn would allow it (reversible).
- *Upload only through an explicit command.* Not chosen: `anet run` should just work, as Ollama's does; uploads stay limited to those who may load models.

## Risks and open questions

- **Decided 2026-11-28 (approved as drafted): encryption on the USB link.** The rules ask for encrypted traffic between components. The board is reached only over a USB cable to the machine running `anet`, with no network; physical access to the board is already not covered (specs/0112 ES3-15). This spec does not encrypt the cable link. Accepted: no encryption on the cable link.
- **Decided 2026-11-28 (approved as drafted): several boards.** One board per machine keeps the choice unambiguous. Several boards need a board identity (its MAC address in the board's information) and a way to name one; left for a later spec.
- **Decided 2026-11-28 (approved as drafted): the system prompt.** The board's system prompt is built into the firmware, so `--system` and API system messages other than it are refused (DGW-6).
- **Serial-port access for the service account.** On Linux the `anet` service account needs the serial device (the `dialout` group); `anet service install` must grant it, which widens the account's rights by one device class.
- **Upload time.** The first `anet run codon` waits about two minutes for the upload and the board's load.

## Status log

- 2026-11-28: Drafted at Ibrahim Rayamah's request ("do it then"), after he chose `anet run codon` over renaming the link tool.
- 2026-11-28: Approved by Ibrahim Rayamah as drafted: no encryption on the USB cable link, one board per machine, the board's built-in system prompt.
- 2026-11-28: Corrected during implementation, before any code: the device signature is made at `anet import` and kept in the bundle (DGW-1, DGW-5), because the site key may be used only by principals allowed `ImportBundle`, while uploads are made by principals allowed `LoadModel` (product programs among them, who may not import). Approved by Ibrahim Rayamah ("Approve the fix").
- 2026-11-28: Found during implementation, before any engine code: the API reports a request's prompt tokens when the reply starts, but the board gave them only in its final record, which would mean a false 0 or a reply held back until it ends. DGW-13 adds a prompt part the firmware sends before the first text. Approved by Ibrahim Rayamah ("Approve DGW-13").
- 2026-11-28: Built and run on the board through `anet` (`3f4bfae2`, `e0c14f5a`, `fb0a48af` and the board-selection test). Implemented. Owed in TODO.md: an earlier version with other bytes uploading, the Linux service account's serial-port access, and `cargo test --workspace` (this spec adds `anet-micro-link` to `anet-serve`; the Mac has under 4 GB free).
