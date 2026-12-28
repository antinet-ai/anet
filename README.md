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

Install it on Linux (x86-64, glibc 2.34 or later), with no administrator rights:

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

Chat with a model:

```bash
anet chat qwen3:4b
```

## Ask your own files

Connect a folder or a database. The model looks up the answer and shows you where it found it.

<p align="center">
  <img src="docs/images/ask-your-files.svg" alt="anet answers two questions from a folder of contracts and a database, and lists its sources" width="800">
</p>

<p align="center"><sub>Recorded on a laptop's CPU with no network. Waits are cut short; the seconds shown are real.</sub></p>

## What you can do

| | Command |
|---|---|
| Connect a folder of text files | `anet connect ~/Documents/contracts` |
| Connect a SQLite database | `anet connect shop.db` |
| Code with Claude Code on a local model | `anet code claude` |
| Code with Codex on a local model | `anet code codex` |
| Bring over your Ollama models | `anet import --from-ollama` |
| Run a GGUF model from Hugging Face | `anet pull hf.co/<owner>/<repository>` |

## Why anet

- **Private.** Models run on your machine, and your files stay there. After the download, no network is needed.
- **Checked.** Every model's signature is verified before it loads.
- **Fits your apps.** It speaks the OpenAI, Anthropic and Ollama APIs.
- **Small to large.** It runs on a 4-core CPU or an NVIDIA GPU. Tiny models run on an [ESP32-S3 board](docs/micro-esp32s3.md).

## Use it from your code

Point any OpenAI client at your machine:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="none")
answer = client.chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

There are also [SDKs](docs/sdks.md) for Python, Node, .NET, Rust and C++.

## Models

| Model | Download | Good at |
|---|---|---|
| `qwen3:0.6b` | 0.6 GB | Quick answers on small machines |
| `qwen3:4b` | 2.5 GB | Everyday chat |
| `lfm2.5:8b-a1b` | 5.2 GB | Questions about your files |
| `gpt-oss:20b` | 12.1 GB | Coding and harder questions |
| `qwen2.5-coder:7b` | 4.7 GB | Code completion in your editor |

## More

Releases are previews, and Linux x86-64 is the one platform they support.

- [Check a release by hand](docs/install.md#check-a-release-by-hand)
- [Install with no network](docs/install.md#install-with-no-network)
- [Build from source](docs/install.md#build)
- [Read the docs](docs/README.md)
