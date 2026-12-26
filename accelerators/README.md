# accelerators

The sub-engine for plug-in accelerator cards. Today it holds one card family, in `npu-card/`: the Hailo-8, Hailo-8L and Hailo-10H.

| Folder | What it is |
|---|---|
| `npu-card/line-4/` | The card runtime for the Hailo-8 and Hailo-8L |
| `npu-card/line-5/` | The card runtime for the Hailo-10H |
| `npu-card/chat/` | Language, vision and speech models on the Hailo-10H |
| `npu-card/fuzz/` | Fuzz target for the model-file parser |
| `scripts/` | Fetching pinned externals, building each line and the card worker, and fuzzing |

`anet` starts the card worker from the `anet-npu-card` crate in `engine/crates/` and passes it only verified model files (specs/0082, 0088).
