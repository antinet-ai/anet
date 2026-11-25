# 0102 Jetson: the CUDA engine on Orin and Thor

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the Jetson Orin Nano 8 GB, Orin NX 16 GB, AGX Orin 64 GB and Jetson Thor T4000 / T5000 rows (wave 1): language models, vision-language models and embedding encoders through llama.cpp's CUDA backend; TODO.md "Hardware coverage (specs/0080)", item "Jetson Orin Nano, Orin NX, AGX Orin and Thor" |
| Affects | `engine/scripts/build-cuda` (Orin and Thor kernels, a JetPack 6 platform), new `release/linux-build/cuda-jetpack6.Dockerfile`, `engine/crates/anet-explain` (the reservation of a GPU that shares the host's memory), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("finish what is left for wave one … If you can't run the test here, just write the code, forget the test, put it in to do") |

## Problem and outcome

Jetson modules sit on factory lines, in robots and in fanless boxes in hazardous areas, and the matrix of specs/0080 marks every model family as runnable on them. Antinet has nothing for Jetson: the CUDA build of specs/0085 carries kernels for data-center and workstation GPUs only, and the field's Orin modules split between JetPack 6 (CUDA 12.6) and JetPack 7.2 (CUDA 13).

Jetson's GPU has no memory of its own: it uses the module's RAM. The engine reserves one file size of its memory budget for a GPU load, which counts the host's copy during the load and nothing for the copy on the device, because on a discrete GPU that copy lives in the GPU's memory. On a Jetson that second copy comes from the same RAM as everything else, so a load would take about twice what the budget recorded and could squeeze the vendor's software, which AGENTS.md section 2 forbids.

Outcome:
- One command builds a CUDA `anet` for Jetson on JetPack 7.2 (Orin and Thor) and one for Orin on JetPack 6.
- Each build links only NVIDIA's driver and answers with the engine's test model.
- On a GPU that shares the host's memory, a load reserves the device's copy too.

## Intent

Build the engine for every Jetson in the matrix, on the CUDA its JetPack ships, and count a Jetson load against the engine's budget in full.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: llama.cpp's CUDA build first for Jetson, rebuilt per JetPack; TensorRT Edge-LLM next for Thor (TODO.md).
  - 2026-11-25: every wave-1 item is finished; checks that need hardware not at hand go to TODO.md.
- **Read from NVIDIA, 2026-11-25:**
  - JetPack 7.2.2 (Jetson Linux 39.2.2, L4T Ubuntu 24.04, kernel 6.8) ships CUDA 13.2.2 and supports Jetson AGX Thor, T5000, T4000 and the whole Orin family (https://developer.nvidia.com/embedded/jetpack/downloads).
  - Thor runs the SBSA CUDA stack, the same toolkit and driver path as Arm servers, so "the exact same binary" built for SBSA runs on it (https://developer.nvidia.com/blog/whats-new-in-cuda-toolkit-13-0-for-jetson-thor-unified-arm-ecosystem-and-more/).
  - JetPack 7.2 has two drivers, SBSA for Thor and nvgpu for Orin, and "a CUDA 13.x package that can run on Orin and Thor" (NVIDIA staff, https://forums.developer.nvidia.com/t/will-jetson-orin-nano-and-all-orin-devices-get-cuda-13-support-one-day/362755). Ollama ships its standard Linux arm64 CUDA 13 build to Orin on JetPack 7.2 after adding compute capability 8.7 (https://github.com/ollama/ollama/pull/16628).
  - Compute capabilities: Orin 8.7 (sm_87), Thor 11.0 (sm_110) (TensorRT Edge-LLM support matrix, https://nvidia.github.io/TensorRT-Edge-LLM/0.11.1/user_guide/getting_started/support-matrix.html).
  - JetPack 6 ships CUDA 12.6 for Orin on Ubuntu 22.04 (glibc 2.35). NVIDIA's redistributable manifest `redist/redistrib_12.6.3.json` carries `linux-aarch64` archives, which are the Jetson (Tegra) builds, apart from `linux-sbsa`; each entry has a SHA-256. `cuda_cudart` 12.6.77 for `linux-aarch64` holds `libcudart_static.a`, `libculibos.a` and the driver stub `lib/stubs/libcuda.so` (checked 2026-11-25).
- **Read from source, 2026-11-25:**
  - **Binding:** the pinned `llama-cpp-sys-2` 0.1.154 links `cudart_static`, `cublas_static`, `cublasLt_static`, `culibos` and the driver `cuda` on Linux, searching `$CUDA_PATH/lib64` and `lib64/stubs`.
  - **Device type:** the pinned llama.cpp reports a CUDA device whose `cudaDeviceProp.integrated` is set as an integrated GPU (`ggml_backend_cuda_device_get_type`), and on such a device takes its free memory from `/proc/meminfo`. Vulkan does the same for integrated GPUs; Metal reports every Apple GPU as discrete.
  - **Reservation:** `anet-explain` reserves the bundle's entry size for a GPU load (`model_memory_for`) and the context's cache for every context whatever the device.
- **Measured (specs/0004 status log, 2026-11-23):** on a discrete GPU a model's own host share is 0.4 file sizes once loaded, through Vulkan and CUDA alike; the backend's setup keeps 350 to 435 MB for the life of the process. The reservation of every GPU load against these figures is TODO.md's "GPU memory peak", a spec of its own.

## Scope

In scope:
- Kernels for Orin (8.7) and Thor (11.0) in the CUDA build for Linux arm64.
- A JetPack 6 platform for Orin with CUDA 12.6 from NVIDIA's Jetson archives.
- The reservation of a load on a GPU that shares the host's memory.
- The answer from each build with the driver stub.
- The threat model entry.

Out of scope:
- The runs on Orin and Thor: no Jetson is at hand, so they are owed to TODO.md.
- TensorRT Edge-LLM for Thor and the GPU route for decision models (their own specs).
- Signed CUDA releases (their own spec, which ships these builds too).
- The reservation figures of every GPU load (TODO.md "GPU memory peak").

## Requirements

| ID | Requirement |
|---|---|
| JET-1 | `engine/scripts/build-cuda linux-aarch64` SHALL build real kernels for compute capabilities 8.7 (Jetson Orin) and 11.0 (Jetson Thor) beside those of specs/0085 CUD-4. |
| JET-2 | `release/linux-build/cuda-jetpack6.Dockerfile` SHALL extend the arm64 release build image with CUDA 12.6.3's compiler, runtime, C++ core libraries and cuBLAS for Jetson, taken from NVIDIA's `linux-aarch64` redistributable archives at pinned versions, and SHALL refuse an archive whose SHA-256 differs from the one pinned from NVIDIA's manifest. |
| JET-3 | `engine/scripts/build-cuda linux-aarch64-jetpack6 <output>` SHALL build `anet` and `anet-worker` with the `cuda` feature in that image for compute capability 8.7 only, write both with their SHA-256, and fail as CUD-4 does if either needs a CUDA library other than `libcuda.so.1`. |
| JET-4 | Given the three test models, each Jetson build SHALL run `anet-explain`'s library tests with the CUDA backend and the toolkit's driver stub, as CUD-5 does. |
| JET-5 | WHEN a language model is loaded on a GPU that shares the host's memory (an integrated GPU), `anet-explain` SHALL reserve twice the bundle's entry size: the host's share that a discrete GPU load reserves, and the copy on the device, which comes from the same memory. WHERE the GPU is discrete, the reservation SHALL be unchanged. |
| JET-6 | `security/threat-model.md` SHALL list CUDA 12.6.3's Jetson archives as a pinned build input and JetPack's driver as site software that runs the Jetson build's GPU code. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| JET-1 | The architecture list in `build-cuda`; `build-cuda linux-aarch64` builds with it. | 2026-11-25: `build-cuda` adds `87-real;110-real` for `linux-aarch64` only (x86-64 has no Jetson). The full arm64 rebuild with the two new architectures is owed: it needs about 17 GB (the 8.5 GB CUDA image and the 8.7 GB target volume of specs/0085), and this Mac had 11 GB free; TODO.md. |
| JET-2 | The image builds for arm64; a changed digest stops it. | 2026-11-25: `anet-cuda-build:0102-linux-aarch64-jetpack6` built from the five archives (nvcc 12.6.85, cudart 12.6.77, cccl 12.6.77, profiler API 12.6.77, cuBLAS 12.6.4.1), each checked; with one digit of the nvcc digest changed the build stopped at `sha256sum -c` ("archive.tar.xz: FAILED"). The first build was empty: the legacy image builder in use does not take a heredoc in `RUN`, so the list is inline and the step now ends by testing that `nvcc` and `libcublas_static.a` exist. |
| JET-3 | `build-cuda linux-aarch64-jetpack6`; the needed-library check. | 2026-11-25, from a `git archive` snapshot of a5f7269e: `anet` 05a0d2cc… and `anet-worker` 8cb1516a… (CUDAARCHS `87-real`, host compiler GCC 13.3 for nvcc), both passing the check that `libcuda.so.1` is the only CUDA library needed. |
| JET-4 | The library tests in each image with the driver stub. | 2026-11-25: JetPack 6 image, `cargo test --release -p anet-explain --features cuda --lib` with Qwen3-0.6B, bge-small and gemma-3-270m: 103 of 103 in 520 s; llama.cpp logged "CUDA driver is a stub library" and answered on the CPU, as designed. The arm64 CUDA 13 image's run is owed with JET-1. |
| JET-5 | Unit tests of the reservation for an integrated and a discrete GPU. | 2026-11-25: `memory::tests` pass 6 of 6 on macOS arm64, among them `a_gpu_sharing_the_host_memory_reserves_the_device_copy_too`, `a_discrete_gpu_reserves_the_entry_size` and `an_integrated_gpu_shares_the_host_memory_and_a_discrete_one_does_not`. |
| JET-6 | Review. | 2026-11-25: `security/threat-model.md` section "The Jetson builds of the engine (specs/0102)". |
| Owed | A Jetson Orin on JetPack 6, one on JetPack 7.2 and a Jetson Thor each load the Qwen3-0.6B test model on `CUDA0`, answer as the CPU does, and report the host memory of the load. | TODO.md "Not yet verified" |

## Design

**One arm64 CUDA 13 build for servers, Thor and Orin on JetPack 7.2.** Thor runs the SBSA stack, and JetPack 7.2 brings Orin onto CUDA 13 too, so the SBSA toolkit's build serves all three once it carries their kernels. Real kernels, not PTX, because a driver can only compile PTX from a toolkit no newer than itself, and the build's toolkit (13.4.3) is newer than JetPack 7.2.2's CUDA 13.2.2. The static CUDA runtime of 13.4 runs on a 13.2 driver under CUDA's minor-version compatibility.

**A second build for JetPack 6.** Orins already in the field run JetPack 6, whose driver supports CUDA 12.6 at most, and a site cannot always reflash a line controller. The Jetson toolkit is shipped as `.deb` packages for Ubuntu and as redistributable archives; the archives install into the release build image unchanged, so the JetPack 6 build keeps the release's glibc 2.34 floor, below JetPack 6's 2.35. NVIDIA signs neither the archives nor their manifest, so the build pins each archive's SHA-256 as read from the manifest over HTTPS, the control specs/0085 used for its Windows run.

**The reservation on an integrated GPU.** The smallest correct change is to count the device's copy where it is host memory: twice the entry size instead of once. The rest of a GPU load's host memory is not counted on any GPU today, and TODO.md's "GPU memory peak" sets those figures from measurement for every GPU at once; guessing them here for Jetson alone would refuse models that fit. Intel and AMD integrated GPUs reached through Vulkan get the same rule, which is right for them for the same reason. Apple GPUs are reported as discrete by Metal and are unchanged.

**Alternatives considered:**
- *Build JetPack 6 on NVIDIA's L4T Ubuntu 22.04 image.* Rejected: a second distribution and toolchain to keep, and a glibc above the release floor, for the same compiler.
- *PTX only for Orin and Thor, as Ollama does for Orin.* Rejected: a JetPack 7.2 driver cannot compile PTX made by the newer toolkit.
- *Reserve the CPU estimate for an integrated GPU.* Rejected: it counts a repack the GPU does not do, and it is no more measured than twice the entry.

**Reversible:** the architecture lists are build settings; the JetPack 6 platform can be dropped when JetPack 6 leaves NVIDIA's support.

## Risks and open questions

- **No Jetson here:** the kernels for 8.7 and 11.0 run only on Jetson. The runs are owed.
- **Minor-version compatibility on Orin's nvgpu driver** is NVIDIA's statement, not shown here.
- **Build time and size:** two more real architectures lengthen the arm64 CUDA build.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Implemented. Found on the way: the build mounts the working tree, so an edit made while it runs breaks it; Jetson builds now run from a `git archive` snapshot of the commit. A half-configured CMake folder left in the target volume by a failed configure stops later runs ("No rule to make target 'Makefile'"); removing the volume clears it. Owed (TODO.md): the full arm64 CUDA 13 rebuild and its tests (disk), and the runs on Jetson Orin (JetPack 6 and 7.2) and Thor.
