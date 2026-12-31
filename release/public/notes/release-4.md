<h2 align="center">New features</h2>

- apps on your Mac can now use anet, at `http://127.0.0.1:11434`
- `anet connections --for-apps on` lets apps answer from your folders and databases
- `anet status` shows the address your apps use

<h2 align="center">Improved</h2>

- names like `qwen3:4b` work on every API
- a clear message when another program already uses anet's address
- `anet editor` on a Mac answers only your account

<h2 align="center">Also in anet</h2>

- reranking for search, on `/v1/rerank`, with a model from `anet pull reranker`
- a [metrics](https://antinet.co/docs/metrics) page for Prometheus
- every caller is checked, and other machines connect only over TLS

<h2 align="center">Security</h2>

- apps can use your models, but not delete them
- apps cannot change your settings or read your records
- apps see your folders and databases only when you allow it
- release 3 on Linux left these open, so please update

<h2 align="center">Changed</h2>

- your scripts read [settings](https://antinet.co/docs/settings) and metrics through anet's socket

<h2 align="center">Install</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

if you had an older version:

```bash
anet stop
curl -fsSL https://antinet.co/install.sh | bash
```
