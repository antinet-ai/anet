# Build and install

## Build

```bash
cd engine
cargo build
```

### On Linux arm64

The runtime is built for Armv8.2 with the dot-product and half-precision instructions (specs/0142), which every supported ARM CPU has, from the Cortex-A55 and A76 on. `GGML_CPU_ARM_ARCH` names another level for a build meant for other machines, such as `armv8.6-a+i8mm`. On a CPU without these instructions the engine refuses to start inference and names what is missing.

### On Windows

Build from a shell where the Visual Studio 2022 Build Tools environment is loaded (`vcvars64.bat`), with CMake, NASM, LLVM and the Vulkan SDK installed and `VULKAN_SDK` set. Two settings are needed for the llama.cpp Vulkan build:

- A short target directory, such as `set CARGO_TARGET_DIR=C:\at`. Under a longer path the Vulkan shader build passes the 260-character path limit.
- `set CMAKE_GENERATOR=Ninja`. The Visual Studio generator runs the steps of the `vulkan-shaders-gen` sub-project out of order and stops with `not a CMake build directory`. The Build Tools' "C++ CMake tools for Windows" component ships Ninja and puts it on the path of the `vcvars64.bat` shell.

Neither is set in `engine/.cargo/config.toml`, because its `[env]` table applies to every platform and a macOS or Linux machine without Ninja would then fail to build. Clone with `git config core.autocrlf false` (or `git clone -c core.autocrlf=false`) when the checkout holds model files, because Git for Windows' default changes their bytes and their digests with them.

#### With NVIDIA's CUDA backend

`engine/scripts/build-cuda` builds the CUDA engine for Linux only (specs/0085). On Windows a developer build with llama.cpp's CUDA backend needs no CUDA installer: take the compiler, runtime and cuBLAS from NVIDIA's redistributable archives (`https://developer.download.nvidia.com/compute/cuda/redist/`, the `windows-x86_64` archives of `cuda_nvcc`, `cuda_cudart`, `cuda_crt`, `cccl`, `libnvvm`, `libcublas`, `cuda_nvrtc` and `cuda_profiler_api` named in `redistrib_<version>.json`, each checked against the SHA-256 the manifest lists), unpack them into one folder, and in the same shell as above:

```bat
set CUDA_PATH=<the folder>
set CUDACXX=%CUDA_PATH%\bin\nvcc.exe
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%
set CUDAARCHS=75-real
cargo build --release -p anet-cli -p anet-serve --features anet-cli/cuda,anet-serve/cuda --bin anet --bin anet-worker
```

`CUDAARCHS` names the GPU generations to compile for (75 is Turing); one generation compiles in about 15 minutes, every generation of specs/0085 takes hours. Unlike the Linux build, the Windows build links cuBLAS as a DLL, so `cublas64_13.dll` and `cublasLt64_13.dll` from `%CUDA_PATH%\bin\x64` must be on the path or beside the executable when it runs; the CUDA runtime is linked statically and NVIDIA's driver is found at run time.

## Install at a site

Preview releases are on https://github.com/antinet-ai/anet. Its `install.sh` downloads the release for the machine, checks its SHA-256, its build provenance and its release key, then runs the install below (or an update) on Linux, or installs for the account on macOS:

```bash
curl -fsSLO https://github.com/antinet-ai/anet/releases/latest/download/install.sh && bash install.sh
```

From an unpacked signed release, on Linux with systemd:

```bash
sudo ./anet service install
```

It creates the account `anet`, sets up the site in `/var/lib/anet` (asking for the first administrator's name and password, and printing the two keys for the auditor), and starts the capped, sandboxed service. A program reaches it once its account is in the group `anet` and bound with `anet-access`.

The release also carries the C library and its headers, and install links them into `/usr/local` through the current release, so a C or C++ product on that machine builds with:

```bash
g++ app.cpp -lanet_client
```

## Update and roll back

Install a newer release; it returns to the old one if the new one does not start:

```bash
sudo anet update <release folder>
```

Go back one release:

```bash
sudo anet update rollback
```

## Releases

`engine/scripts/release.sh` builds and signs an engine release on the build machine (specs/0054), with its archive and checksum for the release page. Public releases are made only by `.github/workflows/release.yml` from a `release-<n>` tag (specs/0079): it builds Linux x86-64 and arm64 and macOS arm64 releases, attests their provenance, publishes them to `antinet-ai/anet` and the SDKs to PyPI (`antinet`), npm (`antinet`), NuGet (`Antinet`) and crates.io (`anet-client`) at version `0.<n>.0`.
