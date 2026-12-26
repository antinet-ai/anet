# engine

The sub-engine for computers (PCs, industrial PCs, workstations, servers and their GPUs and NPUs) and the home of `anet` itself.

| Folder | What it is | Runs on |
|---|---|---|
| `crates/` | The `anet-*` Rust crates: the service, the command line, signing, the model store and the workers | Any computer |
| `runtime/` | The default language-model runtime that `anet` builds in, and the audio codec | Any computer, CPU or GPU |
| `trees/` | The tree-ensemble library behind `.trees` models | CPU |
| `lm/` | The specialist runtime for Intel hardware | Intel CPU, iGPU / Arc and Core Ultra NPU |
| `npu-lm/` | The specialist runtime for the AMD NPU | AMD Ryzen AI NPU |
| `edge-lm/` | The specialist runtime for NVIDIA edge boards | NVIDIA Jetson Thor |
| `rack-llm/` | The specialist runtime that serves one model to many users at once | NVIDIA workstation and data-center GPUs |
| `scripts/` | Build and release scripts | |

In the folder names, "lm" and "llm" both mean language model. Each specialist runtime runs as a capped worker and loads only the model files `anet` has verified.
