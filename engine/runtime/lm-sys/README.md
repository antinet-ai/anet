# anet-lm-sys

The native source of the anet language-model runtime and its raw Rust interface. `native/anet` is the tensor library with its CPU, Metal, Vulkan, CUDA and OpenCL backends; `native/src` loads GGUF models and runs them; `native/common` and `native/tools/mtmd` hold chat templates, sampling helpers and the image and audio front end. `build.rs` builds them with CMake and generates the bindings with bindgen, so a C compiler, CMake and clang are needed.

Use `anet-lm` for the safe interface.
