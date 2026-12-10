# 0137 Loading a verified model without a second copy of it in memory

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's decision of 2026-12-06 to fix the load peak found on the floor machine ("Spec the fix"); `TODO.md` "The floor machine cannot serve LFM2.5-8B-A1B"; the standing rule that every failure found is fixed in the next spec |
| Affects | `engine/crates/anet-trust` (`store.rs`, `bundle.rs`: a verification that records chunk digests and keeps the stored file open read-only; a new `verified_chunks.rs`), `engine/crates/anet-explain` (`llm.rs`: loading a GGUF language model through a chunk-checking `FILE*`; a new `chunk_stream.rs`; the load reservation and the listing's estimate), `engine/crates/anet-serve` (`engine.rs`: the in-process language-model load asks the store for the chunk-verified form; `npu_card/runtime.rs`, `worker/runtime.rs`: each runtime states whether it reads verified chunks), `engine/crates/anet-gguf` (`read_reader`: a header read through any reader, so the load is planned from verified bytes), their tests, `security/threat-model.md` |
| Approved by | Ibrahim Rayamah, 2026-12-06 ("Approve spec 0137"; amendment: "Approve and commit") |
| Model change | No |

## Problem and outcome

A site with an 8 GB machine cannot serve a language model whose weights fit in its memory once loaded. On the floor machine (Ryzen 5 4500U, 7.2 GiB) `anet serve` refused LFM2.5-8B-A1B Q4_0 (4,844 MB file) with `The language model needs 9826211373 bytes` against a 6,000 MiB budget, while `anet list` shows 5,769 MB reserved for the same model once loaded (measured 2026-12-06). The reference engine runs the same file on the same machine. The cause is the engine's own safety measure: on Linux it verifies a model into a sealed in-memory copy and, when the CPU kernels repack weights, reads that whole copy while it also builds the loaded weights, so for the length of the load it holds the model twice.

Outcome:
- On Linux, a CPU load of a GGUF language model reserves at most what the model holds once loaded plus a few MiB, so LFM2.5-8B-A1B loads on the floor machine within a 6,000 MiB budget.
- The bytes the runtime reads are still exactly the bytes the site's signature covers; a stored file changed after verification is refused, not loaded.
- The listing states what a load reserves at its peak, so a site sizes its budget on the truth.

## Intent

Replace the sealed in-memory copy for in-process language-model loads on Linux with a verification that records a digest for every fixed-size chunk of the stored file, and let the runtime read the stored file through a stream that checks each chunk against its digest as it is read.

## Context

- **Measured** (floor machine, 2026-12-06, commit `0e2ba5cc`): the refusal and the listing above; `anet-coverage`, which does not go through the service's store path, reserved 5,297 MiB for the same file on 2026-12-05.
- **Read from source** (`anet-trust/src/store.rs` `verify_bundle_file`, `anet-explain/src/llm.rs` `plan_weights`, at `0e2ba5cc`): on Linux a model file is copied into a memory file sealed with `SHRINK | GROW | WRITE | SEAL`, hashed, and handed to the loader as `/proc/self/fd/<n>`. A CPU load with repacked tensors reads that copy (`use_mmap: false`) and reserves `entry_bytes + held_bytes` while loading, letting the copy go afterwards (specs/0126 MOE-17, MOE-19). Without repacking, the copy is mapped and becomes the weights, so no second copy exists.
- **Read from source** (`engine/patches/llama-cpp-sys-2/llama.cpp/src/llama-mmap.cpp`): `llama_file` built from a `FILE *` uses only `fseeko`, `ftello` and `fread` when memory mapping is off; the file descriptor is asked for only to map. The engine already loads through `LlamaModel::load_from_file_ptr` on Windows (`llm.rs`, specs/0002 WIN-10).
- **Read from source** (`anet-worker-channel/src/sealed.rs`, specs/0028 WRK-5): the separate worker processes receive sealed memory files and check every seal before reading; they are not changed here.
- **Guess**: a sealed memory file cannot have its pages released early, because `F_SEAL_WRITE` makes the kernel refuse hole punching on it; confirmed by a test in this spec (CVL-9) before the design relies on it.
- **Cited** (glibc and musl manuals, `fopencookie(3)`, read 2026-12-06): a stream built from read, seek and close functions; a read that returns -1 makes `fread` report an error.

## Scope

In scope:

- On Linux and Android, the in-process load of a GGUF language model by the engine and by the service without a worker.
- The store verification that records chunk digests and keeps the stored file open read-only, as a second form beside the sealed copy.
- The load reservation, the listing's estimate and the security log for a chunk that does not match.

Out of scope:

- The worker processes (`anet-worker`, the language-model and NPU workers), which keep sealed copies (specs/0028 WRK-5); their load peak is tracked in `TODO.md`.
- Embedding models, projectors, decision models and runtimes, which keep their current forms.
- macOS and Windows, whose loads already read or map the stored file (no sealed copy is made there).

## Requirements

| ID | Requirement |
|---|---|
| CVL-1 | WHEN the store verifies a model file in the chunk-verified form, it SHALL read the stored file once, compute its SHA-256 and the SHA-256 of every 1 MiB chunk (the last chunk shorter), check the whole-file digest and size against the signed bundle as today, and keep the stored file open read-only. |
| CVL-2 | WHEN the engine loads a GGUF language model on the CPU in process on Linux or Android, it SHALL ask the store for the chunk-verified form and SHALL hand the runtime a stream that serves every read from whole chunks of the stored file, each hashed and compared with its recorded digest before any of its bytes are served. |
| CVL-3 | IF a chunk read through the stream does not match its recorded digest, or the stored file is shorter than verified, THEN the stream SHALL fail the read, the load SHALL fail with an integrity error naming the model, and the engine SHALL record a `ModelLoadRefused` security event with the bundle and the chunk index; no part of the model SHALL be used. |
| CVL-4 | WHILE a chunk-verified load runs, the engine SHALL reserve no more than the model's held bytes plus the stream's buffer and the chunk digest list, and SHALL never memory-map the stored file. |
| CVL-5 | The listing SHALL estimate a language model's reservation from the same rule the load uses, so its figure equals what the load reserves at its peak. |
| CVL-6 | WHEN LFM2.5-8B-A1B Q4_0 is chatted with through `anet serve` on the floor machine with a 6,000 MiB budget and repacking on, the service SHALL load it and answer. |
| CVL-7 | The answers of a chunk-verified load SHALL be the same tokens as those of a load through the sealed copy, greedy, on the same prompts. |
| CVL-8 | The worker processes and every model role other than an in-process GGUF language model SHALL be verified and loaded as before this spec. |
| CVL-9 | Before CVL-2 is built, a test SHALL show that the kernel refuses to punch a hole in a memory file carrying `F_SEAL_WRITE`, which is why the copy cannot simply be released as it is read. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| CVL-1 | Unit tests in `anet-trust`: the chunk digests of a fixture file, an empty last chunk, a file of exactly one chunk, a size or digest mismatch refused as today. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `verified_chunks` tests (whole chunks and a short last one for 0 B, 1 B, 1 MiB, 1 MiB + 1 and 3 MiB − 5; a digest or size mismatch refused as before). |
| CVL-2 | Unit test of the stream over a fixture file: reads at random offsets and lengths across chunk edges return the file's bytes; `fseeko`/`ftello`/`fread` through the stream as the runtime uses them. A load of the test model through the stream answers. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `reads_across_chunk_edges_return_the_files_bytes`, `the_runtime_reads_the_verified_bytes_through_the_stream` (seek, tell and fixed reads through the C stream over the signed test model) and `a_chunk_verified_load_answers_as_the_sealed_copy_does`. |
| CVL-3 | Unit test: a fixture file changed in one byte after verification fails the read at that chunk; a load of a test model whose stored file is changed after verification fails with the integrity error, and the security log holds the event. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `a_byte_changed_after_verification_fails_its_chunk`, `a_file_cut_short_after_verification_fails_its_chunk`, `a_chunk_changed_after_verification_fails_the_read_and_is_named`, and `a_file_changed_after_verification_is_refused_and_logged` (the load fails with the integrity error naming the last chunk, and `model_load_refused` with the chunk is in the security log). |
| CVL-4 | Unit test of the reservation for a repacked CPU load in the chunk-verified form; the floor-machine run's reservation (CVL-6). | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `a_chunk_verified_load_reserves_no_copy_of_the_file` (the reservation is the sealed load's less the file plus one chunk and the digests). Floor run: LFM2.5-8B-A1B loaded in a 6,000 MiB budget with 5,502 MB reserved after the load. |
| CVL-5 | Unit test that the listing's figure equals the load's reservation; `anet list` against the load on the floor machine. | Partly shown on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `anet list` gives 5,770 MB for LFM2.5-8B-A1B against 10,613 MB with the sealed copy counted, and the service reserved 5,502 MB once loaded; the listing is the upper figure because it counts the prefix store before it is used. A unit test that compares the listing with the load's own reservation is owed. Linux arm64 in Docker, 2026-12-10 (`a9a8718d`): `the_listing_estimates_what_a_load_reserves` (specs/0134 FLR-1) fails here because it expects the figure a loaded model keeps, while this requirement makes the listing the load's peak: 1,975,793,252 bytes listed against 1,974,729,892, the difference being one 1 MiB chunk and 462 digests. The two requirements disagree; the owner's decision is owed before this row can pass. Found on the way: the NPU-card wrapper runtime did not pass the setting on, so the listing first showed the sealed-copy figure; the trait method is now required of every runtime. |
| CVL-6 | Floor machine: `anet serve --memory-mib 6000 --threads 5`, a chat with LFM2.5-8B-A1B; the reservation in `anet status`. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `anet serve --memory-mib 6000 --threads 5` loaded LFM2.5-8B-A1B Q4_0 with repacking on and answered a chat through the router program's socket; 1.7 GB of memory stayed available. |
| CVL-7 | Test on the test model: greedy answers to three prompts through both forms are the same tokens. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `a_chunk_verified_load_answers_as_the_sealed_copy_does` (twelve greedy tokens through both forms are the same). |
| CVL-8 | The existing `anet-trust`, `anet-explain`, `anet-serve` and worker suites pass unchanged on Linux. | Passed: `anet-serve` library suite 131 passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06 and 123 on macOS; `anet-explain` 152 passed and `anet-trust` 101 passed on macOS (one socket test needs the sandbox off there); `anet-gguf` 15 passed. Linux arm64 in Docker, 2026-12-10 (`a9a8718d`, Rust 1.100.0, a delegated memory cgroup): `anet-serve --test worker` 15 passed; `ANET_TEST_ENGINE=worker cargo test -p anet-serve --test model` 28 passed, 2 failed: the listing test above, and `a_reloaded_model_starts_from_the_prefixes_it_parked`, which expected a worker to park prefixes, outside specs/0143's scope (the test now expects that per engine and passes on both); `anet-explain` library 185 of 186 with every test input (the one failure is the timing test recorded in `TODO.md`, which passes alone); `anet-serve` library 134 passed; `anet-trust` library 109 passed; clippy clean. |
| CVL-9 | Linux test: `fallocate(PUNCH_HOLE)` on a sealed memory file fails with `EPERM`. | Passed on the floor machine (Linux x86-64, Ryzen 5 4500U), 2026-12-06: `a_write_sealed_memory_file_cannot_have_its_pages_released` (`fallocate(PUNCH_HOLE)` gives `EPERM` once `F_SEAL_WRITE` is set, and succeeds before). |

## Design

The store gains a second verified form for model files, chosen by the caller: `verified_bundle` keeps today's sealed copy, and a new `verified_bundle_chunked` returns the stored file open read-only with the digest list (`verified_chunks.rs`). Its single verification pass reads the file in 1 MiB chunks, feeding each chunk to the whole-file hasher and to its own hasher, so it costs one read of the file and two hash computations; the list is about 32 bytes per MiB (150 KB for a 4.8 GB model).

The engine's in-process language-model load on Linux asks for the chunked form. `chunk_stream.rs` builds a `FILE *` with `fopencookie` whose read function serves a request from the chunks it covers: it reads a whole chunk with `pread` from the stored file, hashes it, compares the digest, keeps it as the current chunk, and copies the requested bytes. Seek and tell move a position only. The runtime then loads with memory mapping off through `load_from_file_ptr`, which reads every tensor through that stream into its own buffers or its repacked copies. Nothing holds the file's bytes afterwards, so the reservation is the held bytes alone, plus one chunk.

The chunk digests come from the same pass that checked the signed digest, so a byte served from a chunk whose digest matches is a byte the signature covers; a byte changed after verification is caught when its chunk is read. The stored file stays read-only and private to the engine's account as today, which makes a change unlikely; the check makes it harmless.

Alternatives considered:

- **Release the sealed copy as it is read.** The copy carries `F_SEAL_WRITE`, which the kernel takes to forbid hole punching (CVL-9), and dropping the seal would let the service's own process change it.
- **Map the stored file.** A mapped file changes under the mapping if the file changes, after any check.
- **Keep the copy and count on swap.** The floor machine has 4 GiB of swap, but a site's machine may have none, and the budget would have to promise memory it does not have.
- **Turn repacking off on small machines.** Fits, but drops the CPU kernels that make decoding fast on AVX2.

Trade-offs: the file is read twice from disk at load (once to verify, once to load), as today's copy is; the hash work doubles for the loaded file, a few seconds for 5 GB. Reversible: the chunked form is a second form; removing its caller returns the sealed copy.

Open-source search (SPEC-19): the runtime's reference server maps the file and has no signature check; no project found that streams a signed model through per-chunk digests into this runtime. Chunked hashing itself is the common construction of verified-streaming formats; nothing is imported.

## Risks and open questions

- The worker processes keep the double peak; a site that runs `anet serve --worker` on an 8 GB machine still cannot load this model. Tracked in `TODO.md`.
- `fopencookie` exists in glibc and musl; Android's C library is assumed to provide it and is checked when an Android build is next made.
- `security/threat-model.md` gains the chunk-verified form as a change to the model-integrity control (SPEC-11); the spec stays Approved until it is updated.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-06 | Draft | Claude for Ibrahim Rayamah | Written after the floor machine refused LFM2.5-8B-A1B at a 9.8 GB load peak. |
| 2026-12-06 | Approved | Ibrahim Rayamah | "Approve spec 0137". |
| 2026-12-06 | Approved | Claude for Ibrahim Rayamah | Built and checked on the floor machine. Affects amended: `anet-gguf` gains `read_reader` so the header is read through the verified stream, and the two other runtimes in `anet-serve` must state how they read model files after the NPU-card wrapper was found not to pass the setting on. Threat model updated. CVL-5's unit test and the worker suites on Linux are owed. Awaiting approval of the amendment. |
| 2026-12-06 | Approved | Ibrahim Rayamah | Amendment of Affects approved ("Approve and commit"). Stays Approved until CVL-5's unit test and the Linux worker suites have run (TODO.md). |
