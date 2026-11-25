# 0105 Microcontroller tier: the STM32N6 Neural-ART NPU backend

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the ST STM32N6 row (wave 1); TODO.md "Hardware coverage (specs/0080)", item "Arm Ethos-U55, U65, U85 and ST STM32N6" (STM32N6 remains) |
| Affects | `micro/third-party.lock` and `micro/scripts/fetch-third-party` (ST's NPU runtime and device files, Monocypher), new `micro/targets/stm32n6570-dk/`, new `micro/src/stm32n6/`, new `micro/tests/test_model_signature.cc`, `engine/crates/anet-sign` (a detached signature for device models), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("finish what is left for wave one … If you can't run the test here, just write the code, forget the test, put it in to do") |

## Problem and outcome

ST's STM32N6 is the first general-purpose STM32 with an NPU (Neural-ART, about 600 GOPS) beside a Cortex-M55, and it is going into smart cameras, condition monitors and machine controllers. `micro/` runs on its Cortex-M55 like on any other, but leaves the NPU idle.

ST's NPU runs only models compiled by ST's closed compiler (`stedgeai`). The form a firmware can load at run time is a "relocatable model", which carries Cortex-M code as well as the NPU's command streams and weights; installing one runs its code. ST's loader checks only a magic number, versions and sizes, so a replaced model file would run whatever code it carries.

Outcome:
- `micro/` builds a firmware image for the STM32N6570-DK board with ST's NPU runtime and the tier's CPU kernels.
- A relocatable model is installed only after its Ed25519 signature, made on the build machine, verifies against the site's device key; an unsigned or altered model is refused before any of its bytes run.
- Everything is fetched from pinned sources and built offline.

## Intent

Run ST-compiled relocatable models on the STM32N6's NPU through `micro/`, and refuse any model whose signature does not verify before it is installed.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: the STM32N6's NPU gets a second backend beside the tier's runtime, modelled on OpenMV's, using ST's runtime, with signature checks before a model is installed (TODO.md).
  - 2026-11-25: every wave-1 item is finished; checks that need hardware or tools not at hand go to TODO.md.
- **Read from source, 2026-11-25:**
  - **Runtime:** ST publishes its NPU runtime ("LL_ATON", C sources) inside its STM32N6 application repositories. `STMicroelectronics/STM32N6-GettingStarted-ReID` at commit c56432e0 (tag v1.2.0, archive SHA-256 4b0efff5…) holds it under `Middlewares/stedgeai-lib/Npu/` (`ll_aton/`, runtime version `atonn-v1.1.5-11-g0746bc9c`, and `Devices/STM32N6xx/` with the NPU cache driver), and holds the CMSIS device files and HAL of `STM32Cube_FW_N6` under `STM32Cube_FW_N6/Drivers/`.
  - **Relocatable models:** `ll_aton_reloc_network.h` loads one from memory: `ll_aton_reloc_get_info`, `ll_aton_reloc_install` (copy mode into executable RAM, weights left in place or in external RAM), the buffer getters and setters, then `LL_ATON_RT_RuntimeInit`, `LL_ATON_RT_Init_Network`, `LL_ATON_RT_RunEpochBlock` until done, and `LL_ATON_RT_DeInit_Network`. The loader checks the magic `0x4E49424E`, alignment, the loader and runtime versions, the CPU and build flags; it checks no hash or signature, and the file's CRC field is never read.
  - **Board bring-up:** ST's application enables the NPU clock and reset, the four 448 KiB NPU RAMs (AXISRAM3 to 6) through RAMCFG, and the NPU cache (`npu_cache_enable`) before the first model.
  - **OpenMV** (master e7884bf6) loads only relocatable models on its N6 camera, built with `LL_ATON_OSAL_BARE_METAL`, `LL_ATON_RT_RELOC` and `LL_ATON_SW_FALLBACK`.
  - **Monocypher** 4.0.2 is a single-file C library with Ed25519 (SHA-512) verification in `optional/monocypher-ed25519.c`.
  - **anet-sign** keys hold an Ed25519 key beside the ML-DSA-65 key (specs/0016, signing design).
- **Cited:** no simulator or emulator models the STM32N6 or its NPU (QEMU and Renode stop at earlier STM32 families; ST validates N6 models only on a board). `stedgeai` is downloaded from st.com after sign-in.

## Scope

In scope:
- The pinned ST runtime, device files and HAL, and Monocypher, fetched like the tier's other items.
- The `stm32n6570-dk` target: toolchain, memory layout, start-up, clock and NPU bring-up.
- The NPU backend: verify, install, run, read outputs.
- The device-model signature: `anet-sign micro-model` on the build machine and its check in C, tested together on the host.
- The firmware image linking with the backend and the CPU suite.

Out of scope:
- Compiling a model with `stedgeai` and running it on the board: the compiler needs ST's sign-in and the board is not at hand; both are owed to TODO.md.
- The hybrid Ed25519 and ML-DSA-65 signature of signed device bundles (specs/0072), which supersedes this detached signature once written.
- NXP MCX N (its own spec).

## Requirements

| ID | Requirement |
|---|---|
| N6-1 | `micro/third-party.lock` SHALL pin ST's STM32N6 application archive and Monocypher 4.0.2 by SHA-256, and `fetch-third-party` SHALL unpack only the paths an item's `include` list names, refusing an item whose `include` matches nothing. |
| N6-2 | `micro/targets/stm32n6570-dk` SHALL provide a Cortex-M55 toolchain file, a memory layout for an image the debugger loads in the board's development boot, ST's start-up and system files, and a bring-up that enables the NPU clock and reset, the NPU RAMs and the NPU cache before `main`. |
| N6-3 | `anet_micro_n6_verify_model` SHALL accept a model only if its 64-byte Ed25519 signature verifies, under the 32-byte device key, over the message `"anet micro model v1\n"` followed by the model's SHA-512 digest. |
| N6-4 | `anet_micro_n6_install` SHALL take only a model that `anet_micro_n6_verify_model` accepted in the same call chain, and SHALL refuse, before any byte of the model runs, a model whose size, magic or loader report does not fit the executable RAM and external RAM given. |
| N6-5 | `anet_micro_n6_run` SHALL copy each input into the model's input buffer after checking its size, run the network's epochs until done, and copy each output out after checking its size; IF any size differs, THEN it SHALL fail naming the buffer. |
| N6-6 | `anet-sign micro-model <model> --key <signing-key.json> --out <signature>` SHALL write the 64-byte Ed25519 signature of N6-3 with the key's Ed25519 half, and `--public-out <file>` SHALL write the 32-byte device key. |
| N6-7 | A host test SHALL verify, with the C code of N6-3, a signature made by `anet-sign` from a fixed test key, and SHALL refuse it after one byte of the model, the signature or the key is changed. |
| N6-8 | The `stm32n6570-dk` image SHALL link with GCC 15.2 in the tier's NPU build image, with ST's runtime built bare-metal with relocatable models, and the CPU suite. |
| N6-9 | `security/threat-model.md` SHALL list a relocatable model as code that runs on the device and the signature check as its control. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| N6-1 | `fetch-third-party --item stm32n6-npu-runtime --item monocypher`; an `include` that matches nothing fails. | Run 2026-11-25: both items installed from their pinned archives (ST's, SHA-256 4b0efff5…, unpacked to 46 MB of the four included folders plus `Middlewares/stedgeai-lib/Inc`; Monocypher 38d07179…). A lock naming `no-such-folder` stopped with "include path no-such-folder matches nothing in the archive" and installed nothing. Items without `include` keep their stamps, so nothing else is fetched again. |
| N6-2 | The image links with the target's layout; the map file places the vector table and code in AXISRAM1. | Run 2026-11-25: the map places ST's vector table at 0x34000000 and code at 0x34000350 (1.21 MB, AXISRAM1 and 2), data, zeroed memory and the 64 KiB stack at 0x34200000 to 0x3439A000 (AXISRAM3 to 6), with the data's initial copy in AXISRAM2; the entry is our `Reset_Handler`. The suite's buffers (1.69 MB) do not fit beside its code in AXISRAM1 and 2, so the reset path switches the NPU RAMs on first (a clock and a power bit each, no timer) and an image that runs NPU models will put its data elsewhere (status log). |
| N6-3 | Host tests with the cross-language fixture and changed inputs. | Run 2026-11-25: the micro host suite passes 47 of 47 with `a signed model verifies under its device key`, `a changed model, signature or key is refused` and `a model changed after verifying is caught`; the same three pass on the Corstone-300 simulator's Cortex-M55 (`run-npu-suite corstone-300-u55`, 23 of 23). The domain and SHA-512 are checked in `anet-trust` against FIPS 180-2's SHA-512("abc"). |
| N6-4 | Review against `ll_aton_reloc_network.h`; the board test. | 2026-11-25: reviewed against ST's loader (magic `0x4E49424E`, 4-byte file alignment, 8-byte executable RAM, `rt_ram_copy` and `ext_ram_sz` from `ll_aton_reloc_get_info`); the install re-hashes the bytes before reading them, checks the header's code and weight sizes against the file, then copies in copy mode with cache maintenance. The board test `a verified file that is not a relocatable model is refused` links into the image; its run is owed. |
| N6-5 | Review; the image links. | 2026-11-25: reviewed: buffer counts and every size are checked before any copy; the epoch loop waits on `LL_ATON_RT_WFE`. `anet_micro_n6_run` links into the board image; its run is owed. |
| N6-6 | `anet-trust` unit tests; the command. | Run 2026-11-25: `cargo test -p anet-trust --lib micro_model` passes 3 of 3, with the fixture's device key and signature equal to those made independently by Python's `cryptography` Ed25519. `anet-sign micro-model` wrote a 64-byte signature and a 32-byte key and refused to overwrite an existing signature file. |
| N6-7 | The host test with the committed signature fixture; a signature made by the command. | Run 2026-11-25: the fixture test passes (N6-3); a model signed by `anet-sign micro-model` with a newly generated key verified with the C code ("ok") and was refused after one bit of the model changed ("the model's signature does not verify"). |
| N6-8 | The image build in the NPU build image. | Run 2026-11-25 in `anet-micro-npu:0074-arm64` with GCC 15.2: the image links (text 1,208,252, data 1,112, bss 1,687,664 bytes; SHA-256 22a4877e…) with ST's runtime built bare-metal for relocatable models, the CPU suite and the backend; `nm` shows `ll_aton_reloc_install`, `ll_aton_reloc_get_info`, `LL_ATON_RT_RunEpochBlock`, `npu_cache_enable`, `HAL_RAMCFG_EnableAXISRAM`, `NPU0_IRQHandler` and the backend's functions. |
| N6-9 | Review. | 2026-11-25: `security/threat-model.md`, microcontroller tier, the relocatable model row. |
| Owed | `stedgeai generate --relocatable` of the suite's person-detection model on the build machine; the signed model installed and run on an STM32N6570-DK, its scores against the CPU's; a refused altered model on the board. | TODO.md "Not yet verified" |

## Design

**ST's runtime, fetched, not imported.** The backend needs ST's loader to match the version the compiler builds against byte for byte (the loader refuses any other version), so the runtime is used unedited. It is pinned by archive digest and fetched like CMSIS-NN; the backend lives in `micro/src/stm32n6/`, which is ours.

**Relocatable models only.** A static model is C source that must be compiled into the firmware, so every model change would be a firmware change. A relocatable model is a file the device can receive, which is what Antinet ships. Copy mode runs the model's code from executable RAM the firmware gives, so it never runs from where the file was received.

**Verify, then install.** ST's loader trusts the file; the signature check is the only control between a received file and code running on the device. The message binds a fixed domain string to the model's SHA-512, so a signature for anything else cannot be replayed as a model signature. Ed25519 is the half of Antinet's hybrid key a microcontroller can verify in a few kilobytes; specs/0072 adds the ML-DSA-65 half with signed device bundles.

**Alternatives considered:**
- *Static (compiled-in) models.* Rejected: every model update becomes a firmware update.
- *Checking ST's CRC field.* Rejected: a CRC is no control against a replaced file, and the loader does not read it.
- *Renaming ST's runtime.* Rejected: the loader's version check ties it to the compiler's output, so edits buy nothing and break that tie.

**Reversible:** the detached signature is replaced by specs/0072's bundles; the target is a folder.

## Risks and open questions

- **No board, no compiler here:** the NPU path is unproven until the owed runs.
- **External memory:** models larger than the NPU RAMs need the board's external RAM and flash set up; the backend takes their addresses but this spec does not bring up the xSPI memories.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Implemented. Decisions while implementing: N6-2's wording no longer fixes the memories, because the suite's buffers do not fit beside its code in AXISRAM1 and 2; the suite image keeps code there and data in the NPU RAMs, switched on in the reset path before data is copied. The image starts at its own `Reset_Handler` with ST's vector table (ST's is weak), so it ends runs with an exit code over semihosting like the other device images. ST's secure system file needs `-mcmse`, and the layout keeps an (empty) secure gateway section as ST's scripts do. ST's software-fallback kernels need `Middlewares/stedgeai-lib/Inc`, added to the lock's `include`. Owed (TODO.md): `stedgeai generate --relocatable` of a model (ST's compiler needs a sign-in at st.com), and on an STM32N6570-DK the suite, the signed model's install and run against the CPU's scores, and an altered model refused.
