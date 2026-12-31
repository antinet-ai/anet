<h2 align="center">New features</h2>

- apps reach your models at `http://127.0.0.1:11434` on a Mac too, with no key
- `anet connections --for-apps on` lets those apps answer from your connected folders and databases too
- `anet status` shows the address for apps, and says when another program holds it

<h2 align="center">Improved</h2>

- `qwen3:4b`, the name you pull, now works on every `/v1` route
- on a Mac, the address of `anet editor` answers your account only

<h2 align="center">Security</h2>

- other apps on your computer can use your models, but can no longer delete them, change your settings or read your records. release 3 on Linux allowed that, so please update
- apps read your connected folders and databases only after you allow it

you still do all of this yourself, as before. only a script of yours that read settings or metrics at port 11434 has to change, and use anet's own socket:

```bash
curl --unix-socket ~/.local/share/anet/site/anet.sock http://anet/metrics
```

<h2 align="center">Install</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

if you have release 3, stop it first, so the old version does not keep running:

```bash
anet stop
curl -fsSL https://antinet.co/install.sh | bash
```
