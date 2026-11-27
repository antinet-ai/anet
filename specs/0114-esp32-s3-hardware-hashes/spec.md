# 0114 ESP32-S3: the chip's SHA unit for the chat model's hashes

| Field | Value |
|---|---|
| Status | Draft |
| Implements | specs/0113 ES3C-4 and ES3C-6 (the same checks, made faster); TODO.md "Chat start time (specs/0113)" |
| Affects | `micro/src/model_signature.{h,c}` (a check over a digest the caller computed), `micro/targets/esp32s3/chat/link/` (the hashes through the platform), `micro/targets/esp32s3/chat/firmware/` (the hashes on the chip's SHA unit), `micro/targets/esp32s3/chat/host/` (the same hashes in software), `micro/targets/esp32s3/device.cmake` (ESP-IDF's `mbedtls` component), `micro/targets/esp32s3/chat/tests/`, `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | |

## Problem and outcome

After every restart, and after every upload, the chat board takes about 20 s before it answers anything: `anet run codon` and `anet-micro-link` wait, and a board that restarted by its watchdog is gone for that long. Two thirds of that time goes to hashing the 14.5 MB model in software on a 32-bit core, although the chip has a SHA unit built for exactly this.

Outcome: the board computes the model's SHA-512 (for its signature) and SHA-256 (for its records) on the SHA unit, and answers about 7 s after a start instead of about 20 s, with the same checks: a model that does not verify is still refused before the runtime reads it.

## Intent

Make the chat board's start fast enough that a restart is not felt, without weakening the signature check.

## Context

- **Measured on the ESP32-S3R8 board, 2026-11-28** (a timing build that was not committed; Antinet Codon Beta, 14,488,320 bytes, mapped from flash):

  | Step of the start | Time |
  |---|---|
  | SHA-512 for the signature (Monocypher, software) | 8.30 s |
  | SHA-256 for the records (`micro/src/sha256.cc`, software) | 4.90 s |
  | CRC-32 of the model file (the runtime's own check) | 0.85 s |
  | Copying the model's core to PSRAM | 0.36 s |
  | Reading the 21-token system prompt | 5.21 s |
  | **In all** | **19.6 s** |

  The same SHA-512 through ESP-IDF's PSA crypto API (`psa_hash_compute`, mbedTLS 4 with `MBEDTLS_HARDWARE_SHA`, on by default for the ESP32-S3) took **0.49 s**, and SHA-256 **0.52 s**, over the same bytes.
- **Read from ESP-IDF v6.1.1** (`components/mbedtls/port/sha/core/sha.c`): the SHA unit's DMA cannot read flash, so for input mapped from flash the port feeds the unit block by block from the CPU, which is what was measured. Only one SHA computation runs on the unit at a time.
- **From specs/0105 and 0112:** the device's model signature is Ed25519 over `"anet micro model v1\n"` followed by the model's SHA-512, checked by `micro/src/model_signature.c` with Monocypher, which hashes the model itself.

## Scope

In scope:
- The chat firmware's two hashes of the model at upload and at every start, on the SHA unit.
- The same results on the host build (software), so tests, fuzzing and parity keep running there.

Out of scope:
- The decision firmware's hashes (models of at most 6 MB; a later change can reuse the same API).
- The CRC-32 and the system prompt's reading, the rest of the start.

## Requirements

| ID | Requirement |
|---|---|
| HWH-1 | `micro/src/model_signature` SHALL offer a check of a model's signature over a SHA-512 the caller computed, with the same message and result as the check that hashes the model itself. |
| HWH-2 | The chat link's platform SHALL compute the model's SHA-512 and SHA-256; the chat service SHALL verify the signature over that SHA-512 and SHALL record that SHA-256, and no byte of the model SHALL reach the runtime before the signature verifies (specs/0113 ES3C-4 unchanged). |
| HWH-3 | The chat firmware SHALL compute both hashes on the ESP32-S3's SHA unit through ESP-IDF; IF the SHA unit reports a failure, THEN the model SHALL be refused, never hashed some other way unannounced. |
| HWH-4 | The host build SHALL compute both hashes in software, giving the same digests as the firmware. |
| HWH-5 | On the board, the chat firmware SHALL answer within 10 s of a start with Codon Beta stored. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| HWH-1 | Tests in `micro/tests`: the digest check accepts what the full check accepts and refuses a changed digest, signature or key. | Owed. |
| HWH-2, HWH-4 | The chat tests (host): unsigned, changed and foreign models are still refused; the record's SHA-256 is the file's. | Owed. |
| HWH-3, HWH-5 | On the board: the load record's SHA-256 is the pinned `fbbbad2d…`; `check-esp32s3-chat` passes every step (a changed stored byte and changed, unsigned and foreign uploads refused); the start measured from restart to first answer. | Owed. |

## Design

**Hash where the platform can, verify in one place.** The signature check stays in `model_signature.c`, unchanged in what it checks; it gains an entry that takes the SHA-512 instead of computing it. The chat service asks its platform for both digests, so the firmware uses the SHA unit and the host uses software, and the service's own code is the same on both.

**PSA, not the unit's registers.** ESP-IDF's PSA crypto API already drives the SHA unit, including the block-by-block path for flash. Using it keeps our code to two calls and leaves the hardware details to ESP-IDF's maintained driver.

**Alternatives considered:**
- *Keep the SHA-256 at upload in the state record instead of recomputing it at start.* Rejected: the record would then name a digest nobody checked since the upload, and the SHA unit makes the recomputation cheap.
- *Copy the model to internal RAM so the SHA unit's DMA can read it.* Rejected: 14.5 MB does not fit; the block-by-block path measured 0.49 s already.

**Reversible:** the software hashes stay in the host build, and the firmware's platform functions can be pointed back at them.

## Risks and open questions

- **Image size:** ESP-IDF's `mbedtls` component adds to the app image (0.35 MB of a 1.5 MB partition today); the build's size line is recorded.
- **What is left:** about 6 s remains after this change, mostly the system prompt's reading (5.2 s); a later spec may keep that state across starts.

## Status log

- 2026-11-28: Drafted at Ibrahim Rayamah's request ("lets do this"), after measuring the start on the board.
