# Antinet

Antinet is edge AI and ML infrastructure for air-gapped sites in manufacturing, oil and gas, marine and defense: the models, the data and the compute stay on machines the site controls, and nothing it does needs the internet. A site gets it directly from Antinet, or through a software vendor that offers it beside its own product or embeds its engine, anet, in that product. It runs open language models, decision models and ML models on ordinary industrial PCs, verifies the signature of every model before loading it, gives every user and program a role, keeps a tamper-evident security log and encrypted, pseudonymised records of every decision, and ships with a bill of materials for every release.

## Quick start

```bash
cd engine
cargo build
```

At a site, from an unpacked signed release on Linux with systemd:

```bash
sudo ./anet service install
```

```python
import anet
reply = anet.connect().openai().chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "Hello"}])
```

## Repository

| Path | What it is |
|---|---|
| `engine/` | The anet engine, a Rust workspace |
| `sdk/` | Python, Node, .NET and C++ SDKs |
| `tools/` | Build-machine model conversion tools |
| `vision/` | The video and vision tier, in C++ |
| `typed/` | The typed-decision runtime |
| `specs/` | One approved spec per change |
| `security/`, `SECURITY.md` | Threat model and security bug process |
| `TODO.md` | Open work, owed checks and decisions |

## Documentation

[`docs/`](docs/README.md): [engine](docs/engine.md), [install](docs/install.md), [SDKs](docs/sdks.md), [conversion tools](docs/conversion-tools.md), [vision](docs/vision.md), [typed decisions](docs/typed.md), [contributing](docs/contributing.md).
