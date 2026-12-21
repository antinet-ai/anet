<div align="center">
  <h1>anet</h1>
</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/antinet-logo-white.svg">
    <img src="docs/images/antinet-logo-black.svg" alt="anet logo" width="200">
  </picture>
</p>

<div align="center">
  <p><b>Run open models safely on CPUs, GPUs, NPUs, accelerator cards and microcontrollers.</b></p>
</div>

```bash
cd engine
cargo build --release
./target/release/anet chat qwen3:4b
```

See the [docs](docs/README.md) for building, installing, the SDKs and the model tools.
