# Build and install

## Install for yourself

Releases are previews, for Linux on x86-64 with glibc 2.34 or later (RHEL 9, Debian 12, Ubuntu 22.04 and later) and for Macs with Apple chips and macOS 15 or later. One command installs anet for your account, with no administrator rights:

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

The address leads to `install.sh` on the newest release page of https://github.com/antinet-ai/anet, `https://github.com/antinet-ai/anet/releases/latest/download/install.sh`, which works in its place. On Linux it needs `libgomp.so.1` and `libvulkan.so.1` (Debian and Ubuntu: `libgomp1 libvulkan1`), and names them when they are missing; a Mac needs nothing more. It checks the release's SHA-256 and its Ed25519 signature by Antinet's release workflow, with the `ssh-keygen` the system already has, before anything is installed.

So that your shell finds `anet`, which is linked into `~/.local/bin`, the installer adds one line to the shell's start-up file and says which file it was:

| Shell | File |
|---|---|
| bash | `~/.bashrc`; on a Mac the first of `~/.bash_profile`, `~/.bash_login` and `~/.profile` that exists |
| zsh | `.zshrc` in `$ZDOTDIR`, or in your home folder |
| fish | `fish/conf.d/anet.fish` in `$XDG_CONFIG_HOME`, or in `~/.config` |

To take it out again, delete the line that names `.local/bin` (for fish, delete `anet.fish`). When you type the install in a terminal on Linux, it ends by opening a new shell in the same window, where `anet` works at once; `exit` goes back to the old one. On a Mac, and in a script that runs the installer, no new shell opens, and the installer prints the line that makes `anet` found there. When `~/.local/bin` is already on your `PATH`, neither happens. To have no file changed and no shell opened:

```bash
curl -fsSL https://antinet.co/install.sh | bash -s -- --no-shell-changes
```

Then:

```bash
anet chat qwen3:4b
```

`anet` alone opens a screen with the machine, the models on it and what is loaded, and `c` on a model opens the conversation with it. `anet chat` alone opens a prompt under the Antinet mark and stays open: type a message to chat with the model you used last, `/model qwen3:4b` to choose (and download) one, `/pull <model>` to download one with its progress shown as it goes, or any other command as `/list`, `/status` or `anet status`. `anet chat <model>` opens the same prompt on that model. `/help` lists every command, Ctrl-C stops a reply or a command, and `/bye` or Ctrl-D (Ctrl-Z then Enter on Windows) ends it. `anet chat qwen3:4b "a question"` or a message piped on stdin gets one answer, printed alone, for scripts. `anet run` is the same command. The first `anet chat` or `anet pull` sets up a personal site in the platform's data folder (no name, password or key to copy: you sign in as your computer account), starts its service, and pulls the model. A pull downloads over HTTPS, checks the file's size and SHA-256 against the digest in the release's signed catalog (or the publisher's own, for `hf.co/<owner>/<repository>[:<quantisation>]`), reads its GGUF header and checks that it fits the machine's memory before the model is signed into the store; the service checks it again on its own copy. Models you already have in another local engine's store come over without a download:

```bash
anet import --from-ollama
```

The rest of a day with a model is one short command each, in a shell or in the prompt as `/<command>`:

| Command | What it does |
|---|---|
| `anet list` | The models on this machine, with their size and the memory each takes |
| `anet show <model>` | One model's family, size, quantization, context length and signer |
| `anet ps` | What is loaded now |
| `anet load <model>` | Loads a model before its first message |
| `anet stop <model>` | Frees a model's memory; the next message loads it again |
| `anet rm <model>...` | Removes models |
| `anet status` | The service, its memory and what it is answering |
| `anet stop` | Stops the service; the next command that needs it starts it again |

`anet help <command>` explains any of them.

A personal site, with its models, records and logs, is one folder in the place your system keeps program data:

| System | Folder |
|---|---|
| Linux | `~/.local/share/anet/site`, or `anet/site` under `$XDG_DATA_HOME` when that is set |
| macOS | `~/Library/Application Support/anet/site` |
| Windows | `%LOCALAPPDATA%\anet\site` |

A site an earlier release made in `~/.anet` stays there and keeps working. `--home <folder>` or `ANET_HOME` names another place. Programs written with an [SDK](sdks.md) find the site with no setting. Nothing starts when you log in: the service starts with the first command that needs it. anet never updates itself or looks for a new release; run the install command again to get one.

Apps built for a local model service reach the personal site at `http://127.0.0.1:11434`, with the same API they already speak, and need no key. Where an app insists on one, enter any word: the engine asks the kernel which account opened each connection and answers only yours. A request naming another host, or sent from a web page of another site, is refused. The address gives apps the models and nothing else: your settings, stored models and records are not reachable there, and answers there leave out the folders and databases you connected until you run `anet connections --for-apps on`. When another program already holds the address, `anet` says so as it starts, and `anet status` repeats it. A personal site uses three quarters of the installed memory and computes at normal priority, since the machine is yours. Any other site uses half, so other software on the machine keeps its share. `--memory-mib <n>` on `anet serve` or `anet service install` sets the amount yourself, for example to hold the engine to 2 GB on a small shared machine. How much a model reads and writes at once follows from that memory, and [the engine guide](engine.md) says how to set smaller limits. `anet audit keys` shows the two logs' initial keys that `anet-audit verify` needs.

To turn a personal site into a site for an enterprise, with an administrator, a password and the auditor keys handed out once:

```bash
anet setup --enterprise
```

## Check a release by hand

Each archive on a release page has its SHA-256 beside it and a Sigstore signature that [`cosign`](https://docs.sigstore.dev/cosign/system_config/installation/) checks:

```bash
sha256sum -c anet-<n>-linux-x86_64.tar.gz.sha256
```

```bash
cosign verify-blob anet-<n>-linux-x86_64.tar.gz --bundle anet-<n>-linux-x86_64.tar.gz.sigstore.json \
  --certificate-identity https://github.com/antinet-ai/anet/.github/workflows/release.yml@refs/tags/release-<n> \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

On a Mac write `macos-aarch64` in place of `linux-x86_64`, and `shasum -a 256 -c` in place of `sha256sum -c`. The tag of a release names its source commit, and its release key is [`release/public-key.json`](../release/public-key.json). An installed engine accepts updates signed with that key only, and never an older release. Every release folder holds `LICENSES.txt`, with the licence of all the code in it, and `sbom.cdx.json`, its signed bill of materials.

## Install with no network

On a connected machine, download the archive, its `.sha256`, `.sig` and `.sigstore.json` files and `install.sh` from the release page. Carry them in, then:

```bash
bash install.sh --archive anet-<n>-<linux-x86_64|macos-aarch64>.tar.gz
```

An enterprise install, which exists on Linux only, also checks the Sigstore signature, which needs `cosign` on the machine and Sigstore's trusted root carried in. Save the root on the connected machine:

```bash
cosign initialize && cp ~/.sigstore/root/tuf-repo-cdn.sigstore.dev/targets/trusted_root.json .
```

```bash
bash install.sh --enterprise --archive anet-<n>-linux-x86_64.tar.gz --bundle anet-<n>-linux-x86_64.tar.gz.sigstore.json --trusted-root trusted_root.json
```

## Signed models on the release page

These are for Linux on x86-64.

`anet-models-<n>-inference-runtime-linux-x86_64.tar.gz` is the OpenVINO runtime decision models run on, which needs glibc 2.35 or later, and `anet-models-<n>-sensor-pattern.tar.gz` is a scorer for sensor patterns. Both are signed with the models key, `antinet-models-key.json` on the same page, and are checked by hand as an archive is. A site trusts them only when it names the key; then an engineer imports each one into the running service:

```bash
anet serve --vendor-keys antinet-models-key.json=inference-runtime,sensor-pattern
```

```bash
tar -xzf anet-models-<n>-sensor-pattern.tar.gz && anet import anet-models-<n>-sensor-pattern --as <engineer>
```

`anet-sign-<n>-<platform>.tar.gz` holds `anet-sign`, for signing your own models.

## Build

```bash
cd engine
cargo build
```

### On Linux arm64

The runtime is built for Armv8.2 with the dot-product and half-precision instructions, which every supported ARM CPU has, from the Cortex-A55 and A76 on. `ANET_CPU_ARM_ARCH` names another level for a build meant for other machines, such as `armv8.6-a+i8mm`. On a CPU without these instructions the engine refuses to start inference and names what is missing.

### On Windows

Build from a shell where the Visual Studio 2022 Build Tools environment is loaded (`vcvars64.bat`), with CMake, NASM, LLVM, Python 3 and the Vulkan SDK installed and `VULKAN_SDK` set. Python prepares the sources of the shader compiler, which come with the runtime, and `python` has to be on the path. Two settings are needed for the runtime's Vulkan build:

- A short target directory, such as `set CARGO_TARGET_DIR=C:\at`. Under a longer path the Vulkan shader build passes the 260-character path limit.
- `set CMAKE_GENERATOR=Ninja`. The Visual Studio generator runs the steps of the `vulkan-shaders-gen` sub-project out of order and stops with `not a CMake build directory`. The Build Tools' "C++ CMake tools for Windows" component ships Ninja and puts it on the path of the `vcvars64.bat` shell.

Neither is set in `engine/.cargo/config.toml`, because its `[env]` table applies to every platform and a macOS or Linux machine without Ninja would then fail to build. Clone with `git config core.autocrlf false` (or `git clone -c core.autocrlf=false`) when the checkout holds model files, because Git for Windows' default changes their bytes and their digests with them.

#### With NVIDIA's CUDA backend

`engine/scripts/build-cuda` builds the CUDA engine for Linux only. On Windows a developer build with the runtime's CUDA backend needs no CUDA installer: take the compiler, runtime and cuBLAS from NVIDIA's redistributable archives (`https://developer.download.nvidia.com/compute/cuda/redist/`, the `windows-x86_64` archives of `cuda_nvcc`, `cuda_cudart`, `cuda_crt`, `cccl`, `libnvvm`, `libcublas`, `cuda_nvrtc` and `cuda_profiler_api` named in `redistrib_<version>.json`, each checked against the SHA-256 the manifest lists), unpack them into one folder, and in the same shell as above:

```bat
set CUDA_PATH=<the folder>
set CUDACXX=%CUDA_PATH%\bin\nvcc.exe
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%
set CUDAARCHS=75-real
cargo build --release -p anet-cli -p anet-serve --features anet-cli/cuda,anet-serve/cuda --bin anet --bin anet-worker
```

`CUDAARCHS` names the GPU generations to compile for (75 is Turing); one generation compiles in about 15 minutes, every supported generation takes hours. Unlike the Linux build, the Windows build links cuBLAS as a DLL, so `cublas64_13.dll` and `cublasLt64_13.dll` from `%CUDA_PATH%\bin\x64` must be on the path or beside the executable when it runs; the CUDA runtime is linked statically and NVIDIA's driver is found at run time.

## Install at an enterprise site

Preview releases are on https://github.com/antinet-ai/anet. With `--enterprise`, its `install.sh` downloads the release for the machine, checks its SHA-256, its signature, its Sigstore provenance (with cosign) and its release key, then runs the install below, or an update:

```bash
curl -fsSLO https://antinet.co/install.sh && bash install.sh --enterprise
```

From an unpacked signed release, on Linux with systemd:

```bash
sudo ./anet service install
```

It creates the account `anet`, sets up the site in `/var/lib/anet` (asking for the first administrator's name and password, and printing the two keys for the auditor), and starts the capped, sandboxed service. The first administrator may do everything on the site. Only accounts in the group `anet` reach the service, so add your own and each person's, which takes effect at their next login:

```bash
sudo usermod -aG anet maria
```

Import a model from its GGUF file:

```bash
anet import <model>.gguf --as <administrator>
```

Add the people who use it, as `operator`, `engineer` or `admin`:

```bash
anet person add maria engineer --as <administrator>
```

Each person then chats under their own name:

```bash
anet chat <model> --as maria
```

A program signs in as the computer account it runs under. Put that account in the group `anet`, then name the program:

```bash
sudo usermod -aG anet monitor
```

```bash
anet program add line-monitor --account monitor --as <administrator>
```

The release also carries the C library and its headers, and install links them into `/usr/local` through the current release, so a C or C++ product on that machine builds with:

```bash
g++ app.cpp -lantinet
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

`engine/scripts/release.sh` builds and signs an engine release on the build machine, with its archive and checksum for the release page. Public releases are made only by `.github/workflows/release.yml` from a `release-<n>` tag: it builds the Linux x86-64 release, attests its provenance, publishes it on that tag of `antinet-ai/anet` and the SDKs to PyPI (`antinet`), npm (`antinet`), NuGet (`Antinet`) and crates.io (`antinet`) at version `0.<n>.0`.
