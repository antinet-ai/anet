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

The files you can't paste into a chatbot are often the ones you most need help with, so anet brings the model to them and they never leave your machine. Ask what it would cost to end a contract, and you get the answer with the lines it came from. Ask which product earned the most, and it queries your database instead of guessing. It even runs Codex on your code with nothing but a laptop's processor and no internet connection.

## Get started on Linux

```bash
curl -fsSL https://antinet.co/install.sh | bash
anet chat gpt-oss:20b
```

## Ask your own files

Connect a folder or a database. Answers cite the exact lines or the query.

<p align="center">
  <img src="docs/images/ask-your-files.svg" alt="anet answers two questions from a folder of contracts and a database, and lists its sources" width="800">
</p>

## Bring your tools and models

```bash
anet code claude                       # Claude Code on a local model
anet code codex                        # Codex on a local model
anet import --from-ollama              # the models you already have in Ollama
anet pull hf.co/<owner>/<repository>   # a GGUF model from Hugging Face
```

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

There are [SDKs](docs/sdks.md) for Python, Node, .NET, Rust and C++, and the [documentation](docs/README.md) covers everything else.
