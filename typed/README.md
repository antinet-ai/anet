# anet-typed

Decision models that answer typed questions about a state (a text or any JSON): yes or no, a choice
among options named in the request, or a score on a scale, each with calibrated probabilities. This
is its own Cargo workspace (specs/0046); the anet service runs its models through the runner
(specs/0047).

| Path | What it is |
|---|---|
| `crates/anet-typed-decision` | Question schema, sequence layouts per model family, calibration, answers |
| `crates/anet-typed-api` | Request and answer types, validation and the error body; the HTTP client behind the `client` feature |
| `crates/anet-typed-protocol` | What the anet service and a runner say over their private channel |
| `crates/anet-typed-runner` | The inference engines (ONNX Runtime, llama.cpp, MLX) and the runner, as a worker of the anet service (`runner --channel`) or over HTTP for the development daemon |
| `crates/anet-typed-lang` | Script and language detection for router models |
| `crates/anet-typed-registry`, `crates/anet-typed-server`, `crates/anet-typed` | The development daemon and its command line; they pull over the network and refuse to run without `ANET_TYPED_DEVELOPMENT=1` |
| `crates/anet-typed-mlx`, `crates/anet-typed-mlx-sys` | The Apple GPU engine, behind the runner's `mlx` feature |
| `convert/` | Build-machine Python: ONNX export from the authors' checkpoints, parity checks against their reference code, goldens |
| `docs/api.md` | The HTTP contract the API crate's tests check |
| `docs/decisions`, `docs/families` | Design records and notes per model family |
| `scripts/check-names` | The name check of specs/0046 |

```sh
cargo test --workspace --locked
```
