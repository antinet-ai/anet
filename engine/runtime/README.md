# engine/runtime

The libraries `anet` builds in, as opposed to the specialist runtimes beside this folder that run as separate workers.

| Folder | What it is |
|---|---|
| `lm-sys/` | The native source of the default language-model runtime (GGUF models on the CPU, Metal, Vulkan, CUDA and OpenCL) and its raw Rust interface |
| `lm/` | The safe Rust interface over `lm-sys` |
| `opus/` | The Opus audio decoder |
