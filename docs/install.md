# Build and install

## Build

```bash
cd engine
cargo build
```

### On Windows

Build from a shell where the Visual Studio 2022 Build Tools environment is loaded (`vcvars64.bat`), with CMake, NASM, LLVM and the Vulkan SDK installed and `VULKAN_SDK` set. Two settings are needed for the llama.cpp Vulkan build:

- A short target directory, such as `set CARGO_TARGET_DIR=C:\at`. Under a longer path the Vulkan shader build passes the 260-character path limit.
- `set CMAKE_GENERATOR=Ninja`. The Visual Studio generator runs the steps of the `vulkan-shaders-gen` sub-project out of order and stops with `not a CMake build directory`. The Build Tools' "C++ CMake tools for Windows" component ships Ninja and puts it on the path of the `vcvars64.bat` shell.

Neither is set in `engine/.cargo/config.toml`, because its `[env]` table applies to every platform and a macOS or Linux machine without Ninja would then fail to build. Clone with `git config core.autocrlf false` (or `git clone -c core.autocrlf=false`) when the checkout holds model files, because Git for Windows' default changes their bytes and their digests with them.

## Install at a site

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

`engine/scripts/release.sh` builds and signs an engine release on the build machine (specs/0054).
