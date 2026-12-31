<h2 align="center">New features</h2>

- apps reach your models at `http://127.0.0.1:11434` on a Mac too, with no key
- `anet connections --for-apps on` lets those apps answer from your connected folders and databases
- `anet status` shows the address for apps, and says when another program holds it

<h2 align="center">Improved</h2>

- `qwen3:4b`, the name you pull, now works on every `/v1` route
- on a Mac, the address of `anet editor` answers your account only

<h2 align="center">Security</h2>

- on Linux, a sandboxed app could read your records and change your settings at `127.0.0.1:11434`. apps now get your models and nothing else there, so update if you run release 3

<h2 align="center">Changed</h2>

<p align="center">
what apps get at <code>127.0.0.1:11434</code>
</p>

<table align="center">
  <tr><th></th><th>before, on Linux</th><th>now</th></tr>
  <tr><td>models</td><td>yes</td><td>yes</td></tr>
  <tr><td>connected folders and databases</td><td>yes</td><td>when you switch it on</td></tr>
  <tr><td>settings, records and metrics</td><td>yes</td><td>no</td></tr>
  <tr><td>removing models</td><td>yes</td><td>no</td></tr>
</table>

your own scripts read settings and metrics over the site's socket:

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
