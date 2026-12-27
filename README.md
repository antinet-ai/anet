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

Install it on Linux (x86-64, glibc 2.34 or later), for your account and with no administrator rights:

```bash
curl -fsSL https://github.com/antinet-ai/anet/releases/latest/download/install.sh | bash
```

```bash
anet chat qwen3:4b
```

Releases are previews, and Linux x86-64 is the one platform they support. You can [check a release by hand](docs/install.md#check-a-release-by-hand), [install with no network](docs/install.md#install-with-no-network), [build from source](docs/install.md#build) and [use the SDKs](docs/sdks.md).

See the [docs](docs/README.md) for everything else.
