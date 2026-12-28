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
  <p> Run &amp; serve open weight and ML models safely on CPUs, GPUs, NPUs, accelerator cards and microcontrollers.</p>
</div>

<h2 align="center">get started on Linux</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

```bash
anet pull qwen3:4b
anet chat qwen3:4b
```

<h2 align="center">demos</h2>

<p align="center">
  <a href="docs/images/demo-fix.svg"><img src="docs/images/demo-fix.svg" alt="a coding agent on a local model fixes a failing test" width="32%"></a>
  <a href="docs/images/demo-completion.svg"><img src="docs/images/demo-completion.svg" alt="a local model completes code as it is typed" width="32%"></a>
  <a href="docs/images/demo-invoices.svg"><img src="docs/images/demo-invoices.svg" alt="a local model turns eight invoices into a table" width="32%"></a>
</p>

<h2 align="center">benchmarks</h2>

<table align="left">
  <tr><th align="left"><sub>Granite 3B CPU</sub></th><th align="left"><sub>anet</sub></th><th align="left"><sub>Ollama</sub></th></tr>
  <tr><td><sub>Single request</sub></td><td><sub><b>89 t/s</b></sub></td><td><sub>62 t/s</sub></td></tr>
  <tr><td><sub>Batch requests</sub></td><td><sub><b>90 t/s</b></sub></td><td><sub>58 t/s</sub></td></tr>
  <tr><td><sub>Prompt latency</sub></td><td><sub><b>11 s</b></sub></td><td><sub>40 s</sub></td></tr>
  <tr><td><sub>Batch latency</sub></td><td><sub><b>80 s</b></sub></td><td><sub>195 s</sub></td></tr>
</table>

<table align="right">
  <tr><th align="left"><sub>Qwen3 0.6B CPU</sub></th><th align="left"><sub>anet</sub></th><th align="left"><sub>Ollama</sub></th></tr>
  <tr><td><sub>Single request</sub></td><td><sub><b>137 t/s</b></sub></td><td><sub>113 t/s</sub></td></tr>
  <tr><td><sub>Batch requests</sub></td><td><sub><b>233 t/s</b></sub></td><td><sub>150 t/s</sub></td></tr>
  <tr><td><sub>Prompt latency</sub></td><td><sub><b>4 s</b></sub></td><td><sub>14 s</sub></td></tr>
  <tr><td><sub>Batch latency</sub></td><td><sub><b>33 s</b></sub></td><td><sub>82 s</sub></td></tr>
</table>

<table align="center">
  <tr><th align="left"><sub>LFM2 8B CPU</sub></th><th align="left"><sub>anet</sub></th><th align="left"><sub>Ollama</sub></th></tr>
  <tr><td><sub>Single request</sub></td><td><sub><b>59 t/s</b></sub></td><td><sub>33 t/s</sub></td></tr>
  <tr><td><sub>Batch requests</sub></td><td><sub><b>60 t/s</b></sub></td><td><sub>31 t/s</sub></td></tr>
  <tr><td><sub>Prompt latency</sub></td><td><sub><b>11 s</b></sub></td><td><sub>37 s</sub></td></tr>
  <tr><td><sub>Batch latency</sub></td><td><sub><b>65 s</b></sub></td><td><sub>163 s</sub></td></tr>
</table>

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
    model="qwen3-4b",
    messages=[{"role": "user", "content": "What is inference?"}],
)
print(answer.choices[0].message.content)
```

<h2 align="center">for companies</h2>

```bash
curl -fsSLO https://antinet.co/install.sh && bash install.sh --enterprise
sudo anet import qwen3-4b.gguf --as admin
sudo anet chat qwen3-4b --as admin
```

- read more: [steps](docs/install.md#install-at-an-enterprise-site)

- [SDKs](docs/sdks.md) 
- [documentation](docs/README.md) 
