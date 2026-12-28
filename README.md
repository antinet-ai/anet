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
  <p><b>Specialized inference engine for local AI agents.</b></p>
  <p>Deploy &amp; run open weight and ML models safely on CPUs, GPUs, NPUs, accelerator cards and microcontrollers.</p>
</div>

<h2 align="center">get started on Linux</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

```bash
anet pull gpt-oss:20b
anet chat gpt-oss:20b
```

<h2 align="center">file work demo</h2>

<p align="center">
  <img src="docs/images/ask-your-files.svg" alt="anet answers two questions from a folder" width="800">
</p>

<h2 align="center">benchmarks</h2>

<div align="center">

| LFM2 8B CPU | anet | Ollama |
|---|---|---|
| Single request | **59 tokens/s** | 33 tokens/s |
| Batch requests | **60 tokens/s** | 31 tokens/s |
| Prompt latency | **11 s** | 37 s |
| Batch latency | **65 s** | 163 s |

</div>

<h2 align="center">connects with tools</h2>

```bash
anet code claude                      
anet code codex                       
anet import --from-ollama              
anet pull hf.co/<owner>/<repository>  
```

<h2 align="center">use it from your code</h2>

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="none")
answer = client.chat.completions.create(
    model="gpt-oss-20b",
    messages=[{"role": "user", "content": "What is inference?"}],
)
print(answer.choices[0].message.content)
```

- [SDKs](docs/sdks.md) 
- [documentation](docs/README.md) 
