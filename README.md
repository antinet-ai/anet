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

## Get started on Linux

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

Try it with a small model:

```bash
anet chat qwen3:4b
```

## Ask your own files

Connect a folder or a database. Answers cite the exact lines or the query.

<p align="center">
  <img src="docs/images/ask-your-files.svg" alt="anet answers two questions from a folder of contracts and a database, and lists its sources" width="800">
</p>

<p align="center"><sub>Real recording, sped up. Runs offline on a laptop.</sub></p>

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

- **Private.** Your files stay on your machine, and it works offline.
- **Signed.** No model loads without a valid signature.
- **Compatible.** Apps built for OpenAI, Anthropic or Ollama can use it.
- **Any size of machine.** From an [ESP32-S3 board](docs/micro-esp32s3.md) to an NVIDIA GPU.

## Use it from your code

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="none")
answer = client.chat.completions.create(
    model="gpt-oss-20b",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

[SDKs](docs/sdks.md): Python, Node, .NET, Rust and C++.

## Models

| Memory | Model | Download | Get it |
|---|---|---|---|
| 24 GB | gpt-oss 20B | 12.1 GB | `anet pull gpt-oss:20b` |
| 32 GB | Gemma 4 26B | 16.9 GB | `anet pull hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M` |
| 32 GB | Qwen3 Coder 30B | 18.6 GB | `anet pull hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M` |
| 32 GB | Qwen3.8 27B | 19.4 GB | `anet pull hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M` |
| 96 GB | gpt-oss 120B | 63.4 GB | `anet pull hf.co/ggml-org/gpt-oss-120b-GGUF` |

Less memory? Start with `qwen3:4b`.

## More

Releases are previews. They support Linux on x86-64, with glibc 2.34 or later, and install without administrator rights.

- [Check a release by hand](docs/install.md#check-a-release-by-hand)
- [Install with no network](docs/install.md#install-with-no-network)
- [Build from source](docs/install.md#build)
- [Read the docs](docs/README.md)
