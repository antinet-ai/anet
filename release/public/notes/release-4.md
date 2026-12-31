<h2 align="center">New features</h2>

- your apps now reach anet on a Mac, at `http://127.0.0.1:11434`
- `anet connections --for-apps on` lets apps answer from your folders and databases
- `anet status` shows the address your apps use

<h2 align="center">Improved</h2>

- `qwen3:4b`, the name you pull, works on every API
- anet tells you when another program already uses its address
- on a Mac, `anet editor` answers only your own account

<h2 align="center">Security</h2>

- apps can use your models, but no longer delete them
- apps can no longer change your settings or read your records
- apps read your folders and databases only when you allow it
- release 3 on Linux left these open, so please update

<h2 align="center">Changed</h2>

- scripts read [settings](https://antinet.co/docs/settings) and [metrics](https://antinet.co/docs/metrics) over anet's own socket

<h2 align="center">Install</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

if you had an older version:

```bash
anet stop
curl -fsSL https://antinet.co/install.sh | bash
```
