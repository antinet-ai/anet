# runtime: the libraries anet builds in

The specialist runtimes beside this folder run as separate workers; these are compiled into `anet` itself.

| Folder | What it is |
|---|---|
| `lm-sys/` | The native source of the default language-model runtime (GGUF models on the CPU, Metal, Vulkan, CUDA and OpenCL) and its raw Rust interface |
| `lm/` | The safe Rust interface over `lm-sys` |
| `opus/` | The Opus audio decoder |
