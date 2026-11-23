# 0085 NVIDIA GPUs: the engine with llama.cpp's CUDA backend

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the NVIDIA workstation GPU and NVIDIA data-center GPU rows (wave 1), language and vision-language models; TODO.md "Hardware coverage (specs/0080)", item "NVIDIA GPUs and data-center GPUs" |
| Affects | `engine/crates/anet-explain` (a `cuda` feature, the GPU choice), `engine/crates/anet-serve` and `engine/crates/anet-cli` (the feature passed on), new `release/linux-build/cuda.Dockerfile`, new `engine/scripts/build-cuda`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-22 ("we need all as long as we can rename to ours, test and build … continue") |

## Problem and outcome

Industrial sites with workstations or racks carry NVIDIA GPUs, and the matrix of specs/0080 marks every family as runnable there. Antinet reaches an NVIDIA GPU only through llama.cpp's Vulkan backend (specs/0004), which leaves NVIDIA's own kernels, cuBLAS and tensor cores unused. llama.cpp's CUDA backend is the specialist for language and vision-language models on NVIDIA GPUs (research of 2026-11-21, TODO.md), and the engine's llama.cpp binding already carries it behind a build switch.

This spec is the first of three:
- **This spec:** `anet` builds with llama.cpp's CUDA backend for Linux x86-64 and arm64 (data-center Grace and Blackwell systems), from a pinned CUDA toolkit, and answers with it.
- **The next spec:** signed CUDA releases, with installs and updates that keep a site on the CUDA build, and the CUDA libraries in the SBOM.
- **A later spec:** Jetson, whose CUDA comes with JetPack.

Outcome:
- One command builds a CUDA `anet` for each platform.
- The CUDA build prefers the CUDA device over the same GPU seen through Vulkan.
- The CUDA build needs only NVIDIA's driver on the site.

## Intent

Build the engine with llama.cpp's CUDA backend and prove it builds, links only the driver, and answers.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: llama.cpp's CUDA build is the specialist for language models on NVIDIA GPUs (TODO.md).
  - 2026-11-22: whether a target can be run here is no reason to skip it.
- **Read from source, 2026-11-22:**
  - **Binding:** the pinned `llama-cpp-sys-2` 0.1.154 has a `cuda` feature. It switches on `GGML_CUDA` (NCCL off) and on Linux links the CUDA runtime, cuBLAS and cuBLASLt statically, so the only CUDA library left to load at run time is the driver's `libcuda.so.1`.
  - **Architectures:** the binding sets none, so CMake takes them from the `CUDAARCHS` environment variable.
  - **Engine:** `anet-explain` picks its GPU from llama.cpp's device list (`memory::select_best_gpu`) by type and free memory. It never names a backend, so a CUDA device is used like a Vulkan one. On Linux the engine is always built with Vulkan, so a CUDA build lists each NVIDIA GPU twice.
- **Read from NVIDIA's repositories, 2026-11-22:**
  - **Packages:** the RHEL 9 repositories for `x86_64` and `sbsa` (arm64 servers) carry CUDA 13.4.3 (compiler and runtime 13.4.92, cuBLAS 13.8.0.4).
  - **Signing key:** `D42D0685.pub`, SHA-256 27e46a2d…, fingerprint 610C 7B14 E068 A878 070D A4E9 9CD0 A493 D42D 0685.
- **Release image:** `release/linux-build/Dockerfile` (specs/0079) is AlmaLinux 9 (manylinux_2_34) with GCC 14 and the Vulkan headers. RHEL 9 is the platform those CUDA repositories serve.

## Scope

In scope:
- The `cuda` feature.
- The GPU choice when a GPU is listed under two backends.
- The CUDA build image and build script for `linux-x86_64` and `linux-aarch64`.
- A check that the binary links no CUDA library but the driver.
- An answer from the CUDA build.
- The threat model entry.

Out of scope:
- Signed CUDA releases, install and update (the next spec).
- Jetson (a later spec).
- Windows.
- vLLM and the other NVIDIA specialists of TODO.md (their own specs).
- The run on an NVIDIA GPU: there is none here, so it is owed to TODO.md.

## Requirements

| ID | Requirement |
|---|---|
| CUD-1 | `anet-explain` SHALL have a `cuda` feature that builds llama.cpp with its CUDA backend, passed on by `anet-serve` and `anet-cli` as their own `cuda` features. WHERE the feature is off, the build SHALL be unchanged. |
| CUD-2 | WHEN the engine chooses a GPU, it SHALL prefer a discrete GPU, then a device of the CUDA backend over a device of another backend, then the device with the most free memory. |
| CUD-3 | `release/linux-build/cuda.Dockerfile` SHALL extend the release build image with CUDA 13.4.3's compiler, runtime and cuBLAS development packages at pinned versions, from NVIDIA's RHEL 9 repository for the image's architecture. It SHALL refuse a repository key whose SHA-256 differs from the pinned one, and it SHALL install with package signatures checked. |
| CUD-4 | `engine/scripts/build-cuda <linux-x86_64|linux-aarch64> <output>` SHALL build `anet` and its model worker `anet-worker` with the `cuda` feature in that image for the pinned architectures Turing to Blackwell (`CUDAARCHS` 75, 80, 86, 89, 90, 100, 120 and 121, plus PTX for 120). It SHALL write both executables and their SHA-256 to the output folder. IF either executable needs any CUDA library other than `libcuda.so.1`, THEN it SHALL fail naming it. |
| CUD-5 | The CUDA-built engine SHALL answer a prompt with the engine's Qwen3-0.6B test model, through `anet-explain`'s model tests, on a machine with no NVIDIA GPU (the toolkit's driver stub in place of the driver). |
| CUD-6 | `security/threat-model.md` SHALL list the CUDA toolkit as a pinned build input and NVIDIA's driver as site software that runs the CUDA build's GPU code. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CUD-1 | `cargo check -p anet-cli` without the feature on this Mac; the CUDA build of CUD-4. | 2026-11-22: `cargo check -p anet-cli` passed on macOS arm64 with the feature off. The CUDA build of CUD-4 compiled llama.cpp's CUDA backend through `anet-cli/cuda` and `anet-serve/cuda` five times (2026-11-22 and 23). |
| CUD-2 | A unit test of the GPU order. | 2026-11-22: `memory::tests` (`the_cuda_device_wins_over_the_same_gpu_through_vulkan`, `a_discrete_gpu_wins_over_an_integrated_cuda_device`, `among_cuda_devices_the_most_free_memory_wins`) pass on macOS arm64, and again with `--features cuda` in the CUD-5 run. |
| CUD-3 | The image builds for arm64; a changed key digest stops it. | 2026-11-22: `anet-cuda-build:0085-linux-aarch64` builds from NVIDIA's `sbsa` repository with the pinned packages, signatures checked (8.5 GB). With one digit of `CUDA_KEY_SHA256` changed, the build stopped at `sha256sum -c` ("FAILED") before the key was imported. |
| CUD-4 | `build-cuda linux-aarch64` (native) and `build-cuda linux-x86_64` (emulated); the needed-library check. | 2026-11-22 and 23, `linux-aarch64` on an M4 in Docker: four full builds of 53 to 69 min each ("Finished `release` profile … in 53m 36s"), `anet` 871.6 MB and `anet-worker` 847.5 MB; both pass the needed-library check, whose only CUDA entry is `libcuda.so.1`. A rebuild from the kept target volume took 9.6 s. 2026-11-23, `linux-x86_64` under emulation on the same Mac with `ANET_CUDA_BUILD_JOBS=3`: `anet` 803.0 MB (eb866de7…) and `anet-worker` 777.7 MB (f74e84bb…) pass the needed-library check; the CUDA kernels took about 2 h 20 min of the first run. |
| CUD-5 | `anet-explain`'s model tests with `--features cuda` in the image, with the driver stub. | 2026-11-23: `build-cuda linux-aarch64 <out> <Qwen3-0.6B Q4_K_M> <bge-small-en-v1.5 q8_0> <gemma-3-270m-it Q4_K_M>`: `cargo test --release -p anet-explain --features cuda --lib` passed 99 of 99 in 245 s. llama.cpp logged "failed to initialize CUDA: CUDA driver is a stub library" and answered on the CPU, as designed. |
| CUD-6 | Review. | 2026-11-23: `security/threat-model.md` section "The CUDA build of the engine (specs/0085)" lists the pinned toolkit (CUD-3), the driver-only link (CUD-4) and the site's driver as not yet controlled (next spec). |

## Design

**Both backends in the CUDA build.** On Linux the engine depends on llama.cpp with Vulkan for every x86-64 and arm64 build, and cargo cannot switch a dependency feature off. The CUDA build therefore carries both backends. It lists each NVIDIA GPU twice, and CUD-2 makes it take the CUDA one. A machine whose GPU is not NVIDIA's still runs through Vulkan.

**Static CUDA libraries.** The binding links the CUDA runtime and cuBLAS statically, so a site installs only NVIDIA's driver, which it needs for any GPU work. The executable grows by the size of cuBLAS; no CUDA library version can differ between the build and the site.

**The architectures.** 75 to 121 cover Turing (T4, RTX 20) through Blackwell (B200, RTX 50, GB10), which CUDA 13 supports. PTX for 120 lets a newer GPU compile the kernels at load time.

**The test without a GPU.** The toolkit's driver stub satisfies the loader, and llama.cpp then finds no CUDA device, so the model runs on the CPU. That proves the CUDA build links, starts and answers. Only a GPU can prove the CUDA kernels.

## Risks and open questions

- **GPU unproven here:** the CUDA kernels run only on an NVIDIA GPU. That run is owed.
- **Build time:** the CUDA kernels for nine targets take long to compile, and longer under x86-64 emulation.
- **Executable size:** the static cuBLAS adds several hundred megabytes to `anet`. The next spec decides whether a release ships it that way.

## Status log

- 2026-11-22: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-22: The first link of `anet` failed on a relocation against `stderr`: the binding passes `-fPIC` to CMake for C and C++ only, so nvcc's host code was not position-independent. `build-cuda` sets `CUDAFLAGS=-Xcompiler=-fPIC`.
- 2026-11-23: Findings of the arm64 runs:
  - **Not reproducible:** the four builds gave four different `anet` digests (c1c9d357…, 404ddd72…, 812cab61…, e4852579…) from the same source and image. The next spec, which signs CUDA releases, must find the cause or record the build as unreproducible.
  - **Size:** each executable carries its own static cuBLAS (about 800 MB each). Every test executable would too, so CUD-5 runs the library tests only, the ones that load models. The next spec decides the shipped shape (one executable for both roles, or cuBLAS as a shared library in the signed release).
  - **Test models:** the library tests also load the embedding and sliding-window test models, and import each model into a store beside it, so `build-cuda` takes all three models and copies them to a writable folder.
  - **Build cache:** the cargo target folder lives in the Docker volume `anet-cuda-target-<platform>` (8.7 GB for arm64).
- 2026-11-23: The first x86-64 run under emulation ran out of memory after 2 h 20 min: the compiler was killed on one of llama.cpp's generated Vulkan shader sources while CUDA kernels compiled beside it in Docker's 8 GB VM. `build-cuda` takes `ANET_CUDA_BUILD_JOBS` to limit the jobs, and the run resumed from the target volume. A second run failed because the repository changed under it mid-build; the third passed.
- 2026-11-23: Implemented. The run on an NVIDIA GPU is owed to TODO.md.
- 2026-11-23: First run on an NVIDIA GPU, on the Windows box (Intel Core i5-11400H, NVIDIA GeForce GTX 1650 with Max-Q Design, Turing, compute capability 7.5, 4 GB, driver 610.62 reporting CUDA 13.3). Windows is outside this spec's build, so the build was native: CUDA 13.4.3 taken from NVIDIA's redistributable archives (`redist/redistrib_13.4.3.json`: `cuda_nvcc`, `cuda_cudart`, `cuda_crt`, `cccl`, `libnvvm`, `libcublas`, `cuda_nvrtc`, `cuda_profiler_api`, each checked against the manifest's SHA-256) and unpacked into one folder without an installer, `CUDA_PATH` and `CUDACXX` pointing at it, `CUDAARCHS=75-real`, MSVC 14.44 with Ninja; `cargo test --release -p anet-explain --features cuda --lib --no-run` took 15 min 29 s. With `ANET_TEST_GPU=1` the library tests passed 98 of 98: llama.cpp found the GPU as `CUDA0` and as two Vulkan devices, the engine chose `CUDA0` (CUD-2 on a real machine), and the GPU load test put the whole Qwen3 0.6B Q4_K_M model on it (392 MB of device memory, as through Vulkan), loaded in 636 to 658 ms against 1.4 s through Vulkan, answered in 151 to 158 ms against 180 ms, and its greedy answer equals the CPU's ("Hello!"), where Vulkan's differs in the tail. The test's helper chose its GPU by an order of its own that predates CUD-2 and reported the Vulkan twin; it now asks the engine's `select_best_gpu`. Findings for the next spec: (1) on Windows cuBLAS is linked as a DLL, not statically as on Linux: `dumpbin /dependents` of the CUDA `anet.exe` (117 MB, built the same day with `--features anet-cli/cuda,anet-serve/cuda`) names `cublas64_13.dll`, which loads `cublasLt64_13.dll` (together about 550 MB), while the CUDA runtime is static and the driver is loaded at run time, so a Windows CUDA build ships the two cuBLAS DLLs beside the executable or does not meet CUD-4's driver-only rule; (2) llama.cpp logs for this GPU that Turing parts without tensor cores (GTX 16xx) may run faster with the Pascal kernels (`CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual` and `GGML_CUDA_FORCE_MMQ`), which the architecture list should weigh.
