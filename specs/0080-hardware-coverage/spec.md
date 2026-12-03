# 0080 Hardware coverage: every target, every model family

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The decision of 2026-11-21 that Antinet runs on every kind of hardware an industrial site uses (factory, oil and gas, marine, defense) and that every target runs every neural-network family it can physically hold, decision models and language models alike; never a device for one model kind only. AGENTS.md first paragraph (model-agnostic, air-gapped design point), section 2 (signed models, logged changes, capped resources), section 3 (every decision logged with its model version), section 6 (safety boundary) |
| Affects | This spec (the coverage matrix); `AGENTS.md` (the same matrix, section "Hardware coverage"); `TODO.md` (one item per wave-1 target); every later spec that adds or extends a hardware target |
| Approved by | Ibrahim Rayamah, 2026-11-21 |

## Problem and outcome

Industrial sites run AI on far more than a PC processor. A factory has industrial PCs with NPUs, Jetson boxes on lines, cameras with AI inside the sensor, PLCs with AI modules and battery sensor nodes on microcontrollers. An oil and gas site adds intrinsically safe instruments and fanless boxes in hazardous areas. A defense site adds FPGAs and long-life, trusted-supply parts. Each vendor sells a stack for its own chips only, so a site that wants one signed, logged and reversible way to run its models across all of them has nowhere to go.

Antinet today covers part of this, and unevenly. Language models run on the CPU and on GPUs through Vulkan. The decision runtime reaches the Intel GPU and NPU (specs/0025) but kept language models off them as a scope choice, not a physical limit. The vision tier runs on Rockchip and Sophgo NPUs (specs/0030), and the microcontroller tier on Cortex-M (specs/0069). Nothing records which hardware Antinet means to cover, which model families each one can hold, or which is next. So each new device spec picks its own scope, and model families get left out by habit.

Outcome:
- One matrix lists every hardware target, what each can physically run across ten model families, what Antinet runs on it today and in which wave it comes.
- Every spec that adds a device covers every family the matrix marks for it. It leaves a family out only when the hardware cannot hold or run it, and says so with numbers.
- Every agent and developer sees the matrix while working, because AGENTS.md carries it.

## Intent

The coverage matrix below is the list of hardware Antinet supports or plans to support, and the rule that every target runs every model family it can physically hold.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-21:** Antinet supports all the hardware industrial sites use, and runs CNNs, RNNs, BNNs, encoders, decision models and LLMs on all of it where the hardware allows. A device is never scoped to one model kind. The matrix is copied into AGENTS.md so it is seen while developing.
- **Read from source, 2026-11-21:**
  - `specs/0025-decision-devices` puts decision models on the Intel CPU, GPU and NPU through OpenVINO and lists language models on the GPU and NPU as out of scope.
  - TODO.md pauses "language models on the NPU" and holds "The OpenVINO backend for the NPU" as a later spec.
  - `specs/0030-video-vision` builds the vision tier for Sophon BM1688 and CV186X (SoC mode), RKNN RK3576 and RV1126B, and the CPU through ONNX Runtime on x86-64. Its task graph includes vision-language models on the Sophon TPU and on RK3576 through RKLLM.
  - `specs/0069-micro-tier` runs models on Cortex-M55.
  - `specs/0004` status log: a language model loads on an NVIDIA GTX 1650 over Vulkan on Windows. There is no CUDA build.
- **Cited, web research of 2026-11-21:** the cells of the matrix were checked against vendor documentation, SDK model lists and release notes. The sources behind the language-model and closed-device cells are listed under "Sources" below. Cells still marked `?` were not settled by that research.

## Scope

In scope:
- The matrix: targets, model families, today's state, waves.
- The rules every device spec follows.
- The copy of the matrix in AGENTS.md.

Out of scope:
- Building any target. Each target or group of targets gets its own spec, and this spec only orders them.
- Benchmarks.
- Hardware purchases.
- Hosting models on Antinet's own or rented servers (AGENTS.md).

## Coverage matrix

Model families (columns):

| Column | Family | Examples |
|---|---|---|
| Tr | Classic decision models | Gradient-boosted trees, random forests, SVM, linear models |
| MLP | Small dense nets | Tabular and sensor-feature classifiers, autoencoders |
| CNN | Convolutional nets | ResNet, MobileNet, YOLO, 1-D CNNs for vibration |
| RNN | Recurrent nets | LSTM, GRU |
| BNN | Binary and ternary nets | 1- and 2-bit weight nets for tiny hardware |
| Enc | Transformer encoders | BERT, ViT, Whisper encoder, time-series transformers, embedding models |
| LLM-S | Language models ≤ 4B parameters | Explanation and chat models |
| LLM-M | Language models 7–14B | |
| LLM-L | Language models ≥ 30B | |
| VLM | Vision-language models | Images and text in, text out |

Key:
- ✓ runs on the device.
- ◐ runs with limits: size, operators, static shapes, context length or memory.
- ✗ cannot physically: no memory for it, or the operators do not exist.
- ? not settled by the research.
- ᶜ runs on the general-purpose CPU of the same chip or host, not on the accelerator.
- ᵛ vendor claim only, never shown independently.

Waves:
- **Have:** Antinet runs on it today, at least in part.
- **1:** next, needed across factory, oil and gas and defense.
- **2:** after wave 1.
- **3:** on a customer's request.
- **Watch:** not buildable yet.
- **Closed:** the device runs only its vendor's own models, so Antinet cannot run there.
- **Dropped:** the device takes our models, but its runtime and compiler are closed, so there is no specialist to clone (HWC-11).
- **Factory only:** the supply chain rules it out for defense.

| Group | Target | Tr | MLP | CNN | RNN | BNN | Enc | LLM-S | LLM-M | LLM-L | VLM | Antinet today | Wave |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | x86-64 industrial PC | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ RAM | ◐ RAM, slow | ✓ | Decision models, LLMs, VLMs, vision | Have |
| CPU | ARM64 board or industrial PC | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | ✗ | ◐ | Trees, CNN, RNN, encoders, LLMs up to 14B (0081 records on macOS arm64); binary nets refused, no arm64 kernel | Have |
| GPU | NVIDIA workstation GPU | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ◐ VRAM | ✓ | LLMs over Vulkan and CUDA (GTX 1650, specs/0004, 0085); signed CUDA releases (0106) and decision models on CUDA (0111) built, not yet run | 1 |
| GPU | Jetson Orin Nano 8 GB | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ 8B edge | ✗ | ✓ | CUDA builds for JetPack 6 and 7.2 (0102), not yet run on a Jetson | 1 |
| GPU | Jetson Orin NX 16 GB | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | CUDA builds for JetPack 6 and 7.2 (0102), not yet run on a Jetson | 1 |
| GPU | Jetson AGX Orin 64 GB | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | CUDA builds for JetPack 6 and 7.2 (0102), not yet run on a Jetson | 1 |
| GPU | Jetson Thor T4000 / T5000 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | CUDA build for JetPack 7.2 (0102), not yet run on a Jetson | 1 |
| GPU | Intel iGPU / Arc | ✗ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ◐ | ✗ | ✓ | Decision models (0025) and language models (0100, 0108) built, not yet run on Intel hardware | 1 |
| GPU | AMD Radeon | ✗ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ◐ | ✓ | None | 2 |
| Built-in NPU | Intel Core Ultra NPU | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ◐ static, INT4 | ◐ 26–30B MoE | ◐ | Decision models (0025) and language models with NPU blobs (0100, 0108) built, not yet run on Intel hardware | 1 |
| Built-in NPU | AMD Ryzen AI NPU | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ◐ ≤27B, 4k context | ◐ 35B MoE | ◐ | Language-model worker built (0084, 0107), kernels and an NPU run owed | 1 |
| Built-in NPU | Qualcomm Snapdragon X | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ◐ fixed context | ✗ | ✓ | None | 2 |
| Built-in NPU | Qualcomm QCS6490 | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ◐ 1B | ✗ | ✗ | ? | None | 2 |
| Built-in NPU | Apple Neural Engine | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ◐ | ◐ | ✗ | ? | None | 3 |
| Built-in NPU | NXP i.MX 8M Plus | ✗ | ✓ | ✓ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | None | 2 |
| Built-in NPU | NXP i.MX 95 | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ◐ 0.5B | ✗ | ✗ | ? | None | 2 |
| Built-in NPU | Rockchip RK3588 / RK3576 | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ◐ | ✗ | ✓ | Vision built (0030), VLMs included; not yet run on the board | 2, factory only |
| Built-in NPU | Rockchip RV1126B | ◐ | ✓ | ✓ | ◐ | ◐ | ◐ | ◐ | ✗ | ✗ | ? | Vision built (0030, 0031); run in an arm64 container without the NPU | 2, factory only |
| Built-in NPU | Sophgo BM1684X | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ✓ | ◐ multi-chip | ✓ | None | 3, factory only |
| Built-in NPU | Sophgo BM1688 / CV186X | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ? | ✗ | ◐ | Vision built (0030), VLMs included; not yet run on the board | 2, factory only |
| Plug-in accelerator | Hailo-8 / 8L | ✗ | ✓ | ✓ | ◐ | ◐ | ◐ | ✗ no DRAM | ✗ | ✗ | ✗ | Decision models on the card worker built (0088), parser fuzzed (0104); not yet run on a card | 1 |
| Plug-in accelerator | Hailo-10H | ◐ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ✗ vendor list stops at 4B | ✗ | ✓ | Decision, chat, tools, vision and speech on the card worker built (0088, 0092–0097, 0104); not yet run on a card | 1 |
| Plug-in accelerator | Axelera Metis | ◐ | ✓ | ✓ | ◐ | ◐ | ◐ | ✓ | ◐ 8B, 4k context | ✗ | ? | None | Dropped |
| Plug-in accelerator | Google Coral Edge TPU | ✗ | ✓ | ◐ | ✗ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3, legacy |
| Plug-in accelerator | DeepX DX-M1 | ✗ | ✓ | ✓ | ◐ | ◐ | ? | ✗ | ✗ | ✗ | ✗ | None | 3 |
| Plug-in accelerator | MemryX MX3 | ✗ | ✓ | ✓ | ◐ | ◐ | ? | ✗ no DRAM | ✗ | ✗ | ✗ | None | 3 |
| FPGA | AMD Versal AI Edge | ◐ | ✓ | ✓ | ✓ | ✓ | ◐ | ? | ? | ✗ | ? | None | 2, defense |
| FPGA | AMD Kria K26 | ◐ | ✓ | ✓ | ◐ | ✓ | ✗ | ◐ custom logic | ✗ | ✗ | ✗ | None | 2, defense |
| FPGA | Altera Agilex | ◐ | ✓ | ✓ | ? | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 2, defense |
| FPGA | Lattice CertusPro-NX | ◐ | ✓ | ◐ | ? | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3 |
| DSP | TI TDA4 / AM62A / AM68A | ✓ᶜ | ✓ | ✓ | ◐ | ◐ | ◐ | ◐ᶜ | ✗ | ✗ | ✗ | None | 2 |
| DSP | Cadence / CEVA NPU IP (inside other chips) | ◐ | ✓ | ✓ | ✓ | ◐ | ◐ | ◐ᵛ | ✗ | ✗ | ✗ | None | 3 |
| MCU | Cortex-M without NPU | ✓ | ✓ | ◐ | ◐ | ✓ | ◐ tiny | ✗ | ✗ | ✗ | ✗ | Micro tier on Cortex-M55, run under QEMU (0069); on a Cortex-M4F board (STM32F401RE, 96 KiB RAM, 512 KiB flash) trees, MLP, speech CNN, LSTM, binary net and encoder loaded from signed images and answered as the host does (0132); with the link firmware it runs a task's model as task device board through anet, from signed flash slots (0133) | Have |
| MCU | Arm Ethos-U55 / U65 | ✓ | ✓ | ✓ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | Simulator only (0074, 0103): a Vela-compiled CNN on the Corstone-300 Ethos-U55 and Ethos-U65; no board yet | 1 |
| MCU | Arm Ethos-U85 | ✓ | ✓ | ✓ | ◐ | ◐ | ✓ small | ◐ 1.1B, external DRAM | ✗ | ✗ | ✗ | Simulator only (0074): a Vela-compiled CNN on the Corstone-320 Ethos-U85; no board yet | 1 |
| MCU | ST STM32N6 | ✓ | ✓ | ✓ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | NPU backend with signed relocatable models built (0105), not yet run on the board | 1 |
| MCU | Espressif ESP32-S3 | ✓ | ✓ | ◐ ≤ 8 MB PSRAM | ◐ | ◐ int8 ±1 | ◐ tiny | ◐ Codon Beta 54M, 2-bit, small talk | ✗ | ✗ | ✗ | Trees, MLP, CNN, LSTM, binary net and two-layer encoder loaded from signed slots and answered on an ESP32-S3R8 board with ESP-NN (0112); Antinet Codon Beta signed, verified and chatting on the same board, its replies identical to the host build's (0113) | 1 |
| MCU | Espressif ESP32 (no PSRAM) | ? | ? | ? | ? | ? | ? | ◐ Codon Story 260K, F32 weights, stories only | ✗ 4 MB flash, 520 KB RAM | ✗ | ✗ | Antinet Codon Story signed, verified and writing stories on an ESP32-D0WD-V3 board (4 MB flash, no PSRAM), identical to the host build's (0122); decision models not built (owner's decision) | Have |
| MCU | NXP MCX N | ✓ | ✓ | ◐ | ✓ LSTM | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 2 |
| MCU | ADI MAX78000 / 78002 | ✓ | ✓ | ◐ | ◐ | ◐ binary weights | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3 |
| In-sensor | Sony IMX500 / IMX501 | ✗ | ◐ | ◐ 8 MB | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3 |
| In-sensor | ST sensors with machine-learning core | ✓ trees only | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3 |
| In-sensor | ST sensors with ISPU | ◐ | ◐ | ◐ | ◐ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | None | 3 |
| In-sensor | Bosch BHI260AP | Closed | | | | | | | | | | None | Closed |
| PLC | Siemens S7-1500 TM NPU | ◐ | ✓ | ✓ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | None | 2 |
| PLC | Beckhoff TwinCAT 3 ML (TF3800/TF3810) | ✓ | ✓ | ◐ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | None | 2 |
| PLC | Beckhoff ML Server (TF3820, GPU) | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ? | ? | ✗ | ? | None | 2 |
| PLC | Phoenix Contact PLCnext (MLnext, AXC F XT ML 1000) | ✓ | ✓ | ✓ | ◐ | ? | ◐ | ✗ | ✗ | ✗ | ✗ | None | 2 |
| PLC | CODESYS PLC with a Hailo M.2 card | ✓ | ✓ | ✓ | ◐ | ? | ◐ | ? | ✗ | ✗ | ? | None | 2 |
| PLC | Rockwell LogixAI | Closed | | | | | | | | | | None | Closed |
| Handheld / browser | Rugged Android | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ◐ | ✗ | ◐ | Reaches the site over the SDKs | 3 |
| Handheld / browser | iOS / iPadOS | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ◐ | ✗ | ◐ | Reaches the site over the SDKs | 3 |
| Handheld / browser | Browser (WebGPU, WebAssembly) | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ◐ | ✗ | ◐ | Reaches the site over the SDKs | 3 |
| Server | NVIDIA data-center GPU | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | CUDA build (0085), signed CUDA releases (0106) and decision models on CUDA (0111) built, not yet run on a data-center GPU | 1 |
| Server | AMD Instinct | ✓ᶜ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | None | 2 |
| Server | Intel Gaudi 3 | ✓ᶜ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | None | 3 |
| Server | Qualcomm Cloud AI 100 Ultra | ✓ᶜ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | None | 3 |
| Server | Tenstorrent Wormhole / Blackhole | ✓ᶜ | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | None | 3 |
| Experimental | BrainChip Akida | ✗ | ✓ | ◐ | ◐ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | None | Watch |
| Experimental | Intel Loihi 2 | Research access only | | | | | | | | | | None | Watch |
| Experimental | Innatera Pulsar | ✗ | ◐ | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ✗ | None | Watch |
| Experimental | Mythic M1076 (analog) | ✗ | ✓ | ✓ | ◐ | ✗ | ◐ | ✗ | ✗ | ✗ | ✗ | None | Watch |
| Experimental | EnCharge EN100 (analog) | ✗ | ✓ | ✓ | ? | ? | ◐ | ◐ᵛ | ? | ✗ | ? | None | Watch |

Notes on reading the matrix:
- **Trees ◐ on NPUs:** a tree ensemble can be compiled into tensor operations and run there. No NPU vendor confirms this. The host CPU always runs trees.
- **LLM-L on PC NPUs:** these NPUs share system memory, so the limit is the vendors' toolchains, not the silicon. Intel and AMD now run 26–35B mixture-of-experts models with few active parameters; dense models stop near 8B on Intel and 27B on AMD.
- **FPGA cells:** they assume the vendor's AI toolchain. Custom logic can run more, at much higher engineering cost.
- **BNN ◐:** no vendor lists binary nets directly. The mark is inferred from int8 and int4 support.
- **"Factory only":** Sophgo is on the US Entity List, and the EU has a high-risk-supplier proposal pending.
- **Siemens TM NPU:** it carries an Intel Myriad X, whose last supporting OpenVINO release is 2022.3.1 LTS.

## Requirements

| ID | Requirement |
|---|---|
| HWC-1 | The coverage matrix of this spec SHALL be the list of hardware targets Antinet supports or plans to support. A target SHALL be added, removed or moved between waves only by changing this spec. |
| HWC-2 | WHEN a spec adds or extends a hardware target, it SHALL cover every model family the matrix marks ✓ or ◐ for that target. IF it leaves such a family out, THEN it SHALL name the physical limit (memory, missing operators, toolchain) with figures, and it SHALL NOT leave a family out as a scope choice. |
| HWC-3 | The "Antinet today" cell of a target SHALL name a model family only after a model of that family has been loaded and answered on that hardware, with the run recorded as evidence in the spec that delivered it. |
| HWC-4 | WHERE a target runs models, Antinet SHALL load there only signed models, including each target's compiled device file under its own signature. It SHALL log every load and every decision with the target, the precision and the model version, and SHALL keep every earlier version available for rollback, exactly as on the CPU. |
| HWC-5 | WHERE a target's model compiler is a vendor tool, the compiler SHALL run on the build machine and never on a site. Its version SHALL be pinned and listed in the release's SBOM. |
| HWC-6 | WHERE the target is a PLC or controller module, Antinet SHALL only advise. It SHALL NOT write to process outputs or trigger machine actions (AGENTS.md section 6). |
| HWC-7 | IF a device runs only its vendor's own models, THEN the matrix SHALL mark it Closed and no spec SHALL build for it. |
| HWC-8 | AGENTS.md SHALL carry a copy of the coverage matrix and the rules HWC-2 to HWC-7 and HWC-11. A change to the matrix in this spec SHALL be copied into AGENTS.md in the same change. |
| HWC-9 | Before each release, the matrix's `?` cells and the rows of the targets that release ships SHALL be rechecked against vendor documentation, and every changed cell SHALL be recorded in the status log with its source. |
| HWC-10 | TODO.md SHALL hold one item per wave-1 target, naming the model families that target must cover under HWC-2. |
| HWC-11 | Each device class SHALL run on its own sub-engine, under its own top-level folder, cloned from that class's specialist open-source project and renamed as Antinet's. Each sub-engine SHALL run as a capped worker of `anet`, SHALL load only what `anet` has verified, and SHALL report every load and decision to `anet`'s log. The site SHALL see one service, one model store, one log and one release. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| HWC-1 | Review: the matrix is in this spec, and no other file lists targets. | Checked 2026-11-21: only this spec and its AGENTS.md copy (HWC-8) hold the matrix. |
| HWC-2 | Review of each later device spec against its matrix row. | Applies from the first device spec after approval. |
| HWC-3 | Review: every "Antinet today" entry names a spec whose evidence records a run on that hardware. | Owed at review. The entries above were read from specs 0004, 0025, 0030 and 0069; the reviewer checks each one's evidence. |
| HWC-4 | Each device spec's tests: an unsigned compiled file is refused on that target, and a load writes the target and precision to the log. | Applies per device spec. |
| HWC-5 | Each device spec: the compiler's pinned version appears in the SBOM of the release that ships the target. | Applies per device spec. |
| HWC-6 | Each PLC spec: no code path writes to an output. Reviewed against the module's API. | Applies per PLC spec. |
| HWC-7 | Review of the matrix. | Bosch BHI260AP and Rockwell LogixAI marked Closed, 2026-11-21. |
| HWC-8 | `diff` of the matrix block between this spec and AGENTS.md is empty. | Run 2026-11-21: the "Coverage matrix" section of this spec and the matrix under "Hardware coverage" in AGENTS.md compared with `diff -B`, no difference. AGENTS.md is not tracked in Git, so this check is rerun by hand after each change. |
| HWC-9 | Release checklist entry. | Applies from the next release. |
| HWC-10 | Review of TODO.md. | Added 2026-11-21: "Hardware coverage (specs/0080)" in TODO.md, one item per wave-1 target with its families, plus the families the CPU has never run. |
| HWC-11 | Review of each device-class spec: its own folder, its upstream named with stars or owner, its worker on the channel, and a test that an unverified file is refused. | Applies per device-class spec. `vision/` and `micro/` already follow this layout. |

## Design

**Antinet is the engine that covers everything; its parts are specialists.** Decided by Ibrahim Rayamah, 2026-11-21: each device class gets its own sub-engine, cloned from the specialist open-source project that is best known for that class, renamed and edited as Antinet's own, and kept under its own top-level folder, as `vision/` and `micro/` already are. No single cover-all runtime is cloned to reach every target, so no specialist's quality is traded away to fit a general runtime. The site sees one Antinet: one service, one set of APIs, one signed model store, one security log, one access model, one release. Behind it, `anet` routes each model to the sub-engine for the device it runs on, over the worker channel that the language-model worker (specs/0028), the typed-decision runner (specs/0047) and the vision worker (specs/0031) already use.

What each sub-engine shares with the rest, whatever project it came from:
- **Trust path:** it loads only what `anet` has verified (signed bundles, compiled device files included), and reports every load and decision so `anet` logs it with the target, precision and model version.
- **Limits:** it runs as a capped worker under `anet`'s CPU and memory budget.
- **Release:** it is built on the controlled build machine and listed in the release SBOM with its pinned upstream revision.

The specialist for each device class is picked by research in that class's own spec, following the open-source-first rule: a project with stars that prove its credibility, from a reputable organization, or well known in its own niche. What exists today:
- `engine/` is the computer sub-engine, and the largest. It covers PCs, industrial PCs, workstations and servers, and the GPUs and NPUs inside them, because llama.cpp, its language-model specialist, is built for computers. `anet-decide` (OpenVINO) runs decision models on Intel CPUs, GPUs and NPUs inside it. `engine/` is also where `anet` itself lives: the service, the trust path and the worker channel that every other sub-engine plugs into.
- `typed/` runs typed decisions.
- `vision/` runs vision on Rockchip and Sophgo.
- `micro/` runs on microcontrollers.

Jetson boards and NVIDIA GPUs are computers running Linux, so they belong to `engine/`: llama.cpp's CUDA build for language models, plus the NVIDIA specialist for the other families, picked by research in that spec.
Planned classes, each with its own sub-engine: plug-in accelerators, FPGAs, DSPs, in-sensor chips and PLC modules.

**Alternatives considered:**
- *One device spec at a time, with no matrix.* Rejected: that is how language models were left off the NPU.
- *Support only the targets a first customer has.* Rejected: the decision of 2026-11-21 is to cover all industrial hardware, and the waves already order the work by need.
- *One cover-all runtime cloned for every target (a compiler-based or multi-backend runtime).* Rejected by Ibrahim Rayamah, 2026-11-21: Antinet itself is the one that covers all. A general runtime is weaker on each device than that device's specialist, and it would put one upstream's limits on every target.
- *Keep the matrix only in this spec.* Rejected: agents read AGENTS.md on every task, and HWC-8 keeps the two copies equal.

**Trade-offs:**
- The matrix records what the hardware and its toolchain allow today, from documentation rather than our own runs. HWC-3 keeps the "today" column honest, and HWC-9 keeps the rest current.
- Many sub-engines mean many upstream projects whose security fixes Antinet must take in by hand, as `micro/` already does. Each sub-engine's spec names how its fixes are reviewed and taken each release.
- Waves are a priority order, not a promise of dates. Moving a target between waves is a spec change, which makes it cheap to reverse.

## Risks and open questions

- **Unsettled cells:** several cells rest on vendor claims or one source: the `?` cells, the ᵛ cells, the Siemens TM NPU's model format, and whether the PLCnext ML 1000 module is still sold.
- **Closed vendor toolchains:** Hailo, Axelera, Rockchip, Sophon, TI and the FPGA vendors each ship a closed compiler. HWC-5 keeps them off sites, but their licences and export terms are owed per target.
- **Physical hardware:** almost no wave-1 target is at hand here. Each device spec's checks will go to TODO.md under "Not yet verified" until the hardware is.
- **Open for the reviewer:** is the wave order right? Wave 1 is Jetson and CUDA, the NVIDIA data-center GPU, the Intel GPU and NPU for every family, the AMD NPU, Hailo, Axelera and Ethos-U with STM32N6.

## Sources

Research of 2026-11-21, for the language-model, VLM and Closed cells:
- Intel NPU: https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html, https://docs.openvino.ai/2026/model-server/ovms_demos_vlm_npu.html
- AMD Ryzen AI: https://ryzenai.docs.amd.com/en/1.5/relnotes.html, https://www.amd.com/en/developer/resources/technical-articles/2026/amd-ryzen-ai-software-1-7-release.html
- Qualcomm: https://huggingface.co/qualcomm/Llama-v3-8B-Instruct, https://huggingface.co/qualcomm/Qwen2.5-VL-7B-Instruct, https://docs.radxa.com/en/dragon/q6a/app-dev/npu-dev/LLM/llama3.2-1b-qairt-v68
- Apple: https://huggingface.co/anemll/anemll-Qwen3-4B-ctx1024_0.3.0
- NXP: https://www.nxp.com/design/design-center/software/embedded-software/eiq-genai-flow-conversational-ai-software-pipeline-on-edge-devices:GEN-AI-FLOW, https://community.nxp.com/t5/MCX-Microcontrollers/Does-eIQ-NPU-on-MCXN947-support-transformer-based-model/m-p/2153225
- Rockchip: https://github.com/airockchip/rknn-llm
- Sophgo: https://github.com/sophgo/LLM-TPU
- Hailo: https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi/, https://hailo.ai/products/hailo-software/model-explorer/generative-ai/type/vlm
- Axelera: https://axelera.ai/ai-accelerators/aipu, https://docs.axelera.ai/sdk/release-notes/
- MemryX: https://www.edge-ai-vision.com/2026/01/memryx-unveils-mx4-roadmap-enabling-distributed-asynchronous-dataflow-for-highly-efficient-data-center-ai/
- DeepX: https://docs.sixfab.com/docs/ai-model-deployment-supported-models
- Jetson: https://developer.nvidia.com/blog/accelerate-ai-inference-for-edge-and-robotics-with-nvidia-jetson-t4000-and-nvidia-jetpack-7-1/, https://jetson-ai-lab.com/benchmarks.html, https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html
- FPGAs: https://arxiv.org/html/2504.17376v1, https://community.altera.com/discussions/acceleration/is-spatial-ip-ready-for-llm--transformer-inference/353202/replies/353224, https://www.latticesemi.com/products/designsoftwareandip/intellectualproperty/ipcore/ipcores05/advanced-cnn-accelerator-ip
- TI: https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1354541/am68a-vit-b-s-support-on-tidl-9-2
- Cadence: https://www.cadence.com/en_US/home/tools/ip/ai-ip-platform/neo-npu.html
- Arm Ethos-U85: https://newsroom.arm.com/blog/small-language-model-generative-ai-edge
- ST: https://community.st.com/edge-ai-134/can-stm32n6-run-transformer-or-multi-head-attention-158526, https://www.st.com/content/dam/st-developer-zone/st-edge-ai-suite/edge-ai-explained/pdf/presentation-intelligent-sensor-processing-unit.pdf
- ADI: https://github.com/MaximIntegratedAI/ai8x-synthesis
- Sony IMX500: https://arxiv.org/pdf/2506.18807
- Bosch (Closed): https://community.bosch-sensortec.com/t5/Knowledge-base/FAQs-BHI260AP/m-p/24814
- Siemens TM NPU: https://www.intel.com/content/www/us/en/support/articles/000098200.html, https://cache.industry.siemens.com/dl/files/411/109824411/att_1154699/v2/programming_manual_TM_NPU_Micropython_en-US_en-US.pdf
- Beckhoff: https://www.beckhoff.com/en-us/products/automation/twincat/tfxxxx-twincat-3-functions/tf3xxx-measurement/tf3820.html
- Phoenix Contact: https://www.phoenixcontact.com/mlnext, https://plcnext.help/te/Product_range/AXC_F_XT_ML_1000.htm
- Rockwell (Closed): https://literature.rockwellautomation.com/idc/groups/literature/documents/rn/logix-rn017_-en-p.pdf
- BrainChip: https://brainchip.com/ready-to-use-akida-neural-network-models/
- Mythic: https://www.businesswire.com/news/home/20251217546249/en/
- EnCharge: https://www.engineering.com/encharge-ai-announces-en100-for-on-device-computing/
- Server accelerators: https://docs.vllm.ai/projects/gaudi/en/latest/getting_started/validated_models.html, https://github.com/quic/efficient-transformers, https://github.com/tenstorrent/tt-inference-server/releases

## Status log

- 2026-11-28: ESP32-S3 row's LLM-S cell set to ◐ by specs/0113 (approved by Ibrahim Rayamah on 2026-11-27), copied into AGENTS.md. Antinet Codon Beta (`1.0.0-beta.1`) runs on the board with limits: 54M parameters at 2 bits (13.8 MB), a 512-token context, about 2.3 to 2.5 tokens/s and the first reply text 3 to 5 s after a message (measured on the ESP32-S3R8 board), facts that are often wrong (it is for small talk, not for answers anyone acts on), and one model filling the board's 16 MB flash, so the board keeps no earlier version and runs no decision model beside it. LLM-M and larger stay ✗: a 7B model at 2 bits needs about 1.75 GB. "Antinet today" records the board run of specs/0113 (HWC-3): the signed model verified, loaded and gave the host build's replies token for token on 10 prompts.
- 2026-11-27: Espressif ESP32-S3 row added by specs/0112 (approved by Ibrahim Rayamah on 2026-11-26, wave 1 with no factory-only limit), copied into AGENTS.md. Language and vision-language models are ✗ for a physical limit: the board has 512 KB of internal SRAM, 8 MB of PSRAM and 16 MB of flash, and the smallest useful language model, about 0.5B parameters at 4 bits, needs about 300 MB. CNN is ◐ because a model's arena past the internal SRAM runs from PSRAM; RNN is ◐ because ESP-NN has no recurrent kernel and LSTMs run on the reference kernels; binary nets are ◐ because no kernel packs 1-bit weights, so ±1 weights run as int8; encoders are ◐ for size. "Antinet today" names the families that loaded and answered on the board, recorded in specs/0112 (HWC-3).
- 2026-11-22: Ethos-U55 and Ethos-U85 rows: "Antinet today" records the specs/0074 simulator runs, marked simulator only, since no board has run them (HWC-3).
- 2026-11-21: ARM64 CPU row's "Antinet today" updated from the specs/0081 records (trees, LSTM and GRU, a 14B language model, the binary convolution refused).
- 2026-11-21: Axelera Metis dropped by Ibrahim Rayamah: its runtime and compiler are closed binaries, so no specialist can be cloned under HWC-11. The new wave "Dropped" records it.
- 2026-11-21: Specialist research (HWC-9). Cells changed, with sources:
  - Intel NPU LLM-L ✗ → ◐: Qwen3-30B-A3B and Gemma4-26B-A4B MoE models on the NPU in OpenVINO 2026.4 (https://docs.openvino.ai/releasenotes).
  - AMD NPU LLM-M → ◐ up to 27B at 4k context, LLM-L ✗ → ◐ for 35B-A3B MoE (https://github.com/ROCm/FastFlowLM/blob/main/src/model_list.json).
  - Hailo-10H LLM-M ◐ → ✗: the vendor's model list stops at 4B and customers cannot compile their own language models (https://github.com/hailo-ai/hailo_model_zoo_genai, https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497).
  - Axelera Metis LLM-M context 1k → 4k (https://docs.axelera.ai/sdk/release-notes/).
- 2026-11-21: Approved by Ibrahim Rayamah, who added that `engine/` is the computer sub-engine and the largest, since llama.cpp is built for computers; Jetson and NVIDIA GPUs therefore go into `engine/`. Wave-1 items added to TODO.md (HWC-10).
- 2026-11-21: Ibrahim Rayamah decided the architecture: one sub-engine per device class, cloned from that class's specialist project, behind the one Antinet service; no cover-all runtime. Design rewritten and HWC-11 added.
- 2026-11-21: Drafted at Ibrahim Rayamah's request. Matrix cells checked against vendor documentation the same day. The draft table had several cells wrong, now corrected: Sophgo BM1684X runs 7–14B and multi-chip 32B models, Axelera runs language models up to 8B, the i.MX 95 NPU runs only a 0.5B language model, Kria's DPU is CNN-only and deprecated, and Bosch BHI260AP and Rockwell LogixAI are closed.
- 2026-11-25: "Antinet today" updated for the work of specs/0102 to 0106 and 0111 (builds, not runs, except the GTX 1650 CUDA run of specs/0085), copied into AGENTS.md; the two matrix blocks compared byte for byte, equal.
