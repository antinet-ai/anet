# micro

The sub-engine for microcontrollers: Cortex-M boards, the Ethos-U NPUs, ESP32 and ESP32-S3, and STM32. It runs decision models (trees, dense nets, CNNs, recurrent nets, binary nets, small encoders) and small language models from signed images, in C and C++.

| Folder | What it is |
|---|---|
| `runtime/` | The model runtime that every board builds on |
| `src/`, `include/` | The `anet_micro` library and its public headers: model checks, signature verification, trees, the serial link and the STM32N6 NPU backend |
| `operators/` | The lists of operators each build includes |
| `targets/` | One folder per board or simulator, with its firmware |
| `tests/`, `replay/`, `fuzz/` | Tests, recorded inputs replayed against a model, and fuzz targets for everything read from outside |
| `tools/` | Build-machine tools, such as the NPU compiler step |
| `scripts/` | Fetching pinned externals and running each board's suite |

A board talks to `anet` over a serial link, whose host side is the `anet-micro-link` crate in `engine/crates/`.
