# Antinet

Antinet is infrastructure for industrial and data-sensitive companies to own their intelligence: the models, the data and the compute stay on machines the company controls. Software vendors embed its engine, anet, in their products. It runs open language models and small decision models on ordinary industrial PCs, verifies the signature of every model before loading it, gives every user and program a role, keeps a tamper-evident security log and encrypted, pseudonymised records of every decision, and ships with a bill of materials for every release. A fully offline site is the strictest deployment mode, not the only one.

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
