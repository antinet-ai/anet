# anet-typed

Decision models that answer typed questions about a state (a text or any JSON): yes or no, a choice
among options named in the request, or a score on a scale, each with calibrated probabilities. This
is its own Cargo workspace; the anet service runs its models through the runner.

| Path | What it is |
|---|---|
| `crates/anet-typed-decision` | Question schema, sequence layouts per model family, calibration, answers |
| `crates/anet-typed-api` | Request and answer types, validation and the error body; the HTTP client behind the `client` feature |
| `crates/anet-typed-protocol` | What the anet service and a runner say over their private channel |
| `crates/anet-typed-runner` | The inference engines (ONNX Runtime, the GGUF runtime, MLX) and the runner, as a worker of the anet service (`runner --channel`) or over HTTP for the development daemon |
| `crates/anet-typed-lang` | Script and language detection for router models |
| `crates/anet-typed-registry`, `crates/anet-typed-server`, `crates/anet-typed` | The development daemon and its command line; they pull over the network and refuse to run without `ANET_TYPED_DEVELOPMENT=1` |
| `crates/anet-typed-mlx`, `crates/anet-typed-mlx-sys` | The Apple GPU engine, behind the runner's `mlx` feature |
| `convert/` | Build-machine Python: ONNX export from the authors' checkpoints, parity checks against their reference code, goldens |
| `docs/api.md` | The HTTP contract the API crate's tests check |
| `docs/families` | Notes per model family |

```sh
cargo test --workspace --locked
```

## The runner the anet service starts

The service's runner holds no ONNX Runtime and downloads nothing at build time; it loads the signed
`typed-decision-runtime` bundle the service hands it:

```sh
cargo build --release -p anet-typed --no-default-features --features runtime-from-bundle
```

The default build (`downloaded-runtime`) links ONNX Runtime in, for the development daemon only.

## Models on an 8 GB machine

Measured through the service with three threads and ONNX Runtime 1.28.0:

| Model | Weights | Machine | Peak memory | Five questions, median |
|---|---|---|---|---|
| Largha v1 (mmBERT-small, 144M) | 264 MiB | Apple M4, macOS | 1,481 MiB | 112 ms |
| Largha v1 | 264 MiB | 6-core x86-64, Linux | 1,408 MiB | 215 ms |
| Laya multilingual (mmBERT-base, 322M) | 614 MiB | Apple M4, macOS | 2,500 MiB | 155 ms |
| Laya multilingual | 614 MiB | 6-core x86-64, Linux | 3,061 MiB | 429 ms |

The peak is reached while the model loads. On Linux requests stayed below it, twenty questions about
a long text included.

The service reserves four times a model's graph and weight bytes plus 768 MiB. **Largha is the
default on an 8 GB machine**, where the engine has about 2 GB: its reservation of about 1.8 GB leaves
no room for a resident explanation model beside it. Laya multilingual needs about 3.2 GB and suits a
16 GB machine. Folding these graphs once on the build machine, rather than at every load, should
roughly halve the peak.
