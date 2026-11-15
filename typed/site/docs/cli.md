---
title: CLI reference
nav: CLI
description: Every anet-typed command and flag: run, pull, serve, list, ps, show, stop, rm, cp, create, preset, update and mcp.
order: 2
---

# CLI reference

anet-typed is a single binary: the CLI, the server and the model runners. If you have used Ollama, the commands will feel familiar.

| Command | What it does |
|---|---|
| `anet-typed serve` | Start the server on `127.0.0.1:11435` |
| `anet-typed run MODEL [STATE]` | Answer questions about a state, or open a prompt; pulls and loads the model as needed |
| `anet-typed pull MODEL` | Download a model from the registry |
| `anet-typed list` (`ls`) | List models on this machine |
| `anet-typed ps` | List models loaded in memory |
| `anet-typed show MODEL` | Show a model's details, capabilities and license |
| `anet-typed stop MODEL` | Unload a running model |
| `anet-typed stop` | Stop the server that the CLI started |
| `anet-typed mcp [--http [ADDR]]` | Serve the models to AI agents over MCP ([Agents](/docs/agents)) |
| `anet-typed rm MODEL…` | Remove one or more models |
| `anet-typed cp SOURCE DESTINATION` | Copy a model under a new name |
| `anet-typed create NAME [-f Modelfile]` | Create a model from a [Modelfile](/docs/modelfile) |
| `anet-typed update [--check]` | Install the latest release over this one |
| `anet-typed -v` | Print the server's (and the client's) version |

Every command except `serve` and `update` talks to the server at `ANET_TYPED_HOST`. When nothing answers there and the address is local, the CLI (except `anet-typed stop` without a model) starts `anet-typed serve` in the background, logging to `~/.anet-typed/logs/server.log` (or `server.log` in `ANET_TYPED_LOG_DIR`).

## Model names

Models are referenced as `name:tag`; without a tag, `latest` is used. Names are case-insensitive.

```shell
anet-typed run laya                 # same as laya:latest, a router
anet-typed run laya:multilingual
anet-typed pull laya:en-fp32
```

A model such as `laya:en` carries an fp16 and an fp32 graph that share one weights file. The precision is picked when the model loads: fp16 on a CUDA GPU, fp32 on the CPU. The `-fp16` and `-fp32` tags pin one.

## anet-typed run

```shell
anet-typed run laya --preset triage "Your app crashed during checkout and I was charged twice. Please refund one of the charges."
```

`run` connects to the server (starting it if needed), pulls the model if it is not on this machine, loads it and prints one row per question: the answer, a bar and its probability.

| Flag | Effect |
|---|---|
| `--preset NAME` | Use a preset: built-in (`triage`, `email`, `guard`, `moderation`, `router`, `agent`, `decima-guard` or `decima-guard-web`) or one you saved with [`anet-typed preset create`](#anet-typed-preset) |
| `--questions FILE\|@FILE\|JSON` | Use these questions (question id → question), overriding the model's own: a file path, `@file` (`@-` for stdin), or inline JSON starting with `{` |
| `--ask TEXT` | Ask a question; repeat for more. Alone it is a yes/no question; the `--choice` or `--level` flags after it make it a choice or a score. The questions are `q1`, `q2`, … in order |
| `--choice LABEL[=DESC]` | An option of the `--ask` before it, with an optional description |
| `--level LEVEL` | A level of the `--ask` before it, lowest first |
| `--format text\|json` | `text` (default) prints the table; `json` prints the full [`/api/decide`](/docs/api#decide) response |
| `--keepalive DURATION` | How long to keep the model loaded afterwards: `5m`, `1h`, `0` (unload now), `-1` (keep loaded) |
| `--verbose` | Also print every option's probability, the routing decision and the timings |
| `--state-json` | Parse the state as JSON. A state that looks like a JSON object or array is detected anyway |
| `--image FILE` | A PNG image to decide about, for a vision model (`decider:2b-vision`). It goes with every state, in the REPL too |

Where the questions come from, first match wins: `--ask`, `--questions`, then `--preset`, then questions built into the model (qwen3guard's, or ones added with a Modelfile), then the `triage` preset. When `run` falls back to `triage` it says so on stderr.

`--questions` takes the JSON straight on the command line too, the way `curl -d` does: a value that starts with `{` is inline JSON, and anything else is a file path. `@file` is always a file (handy if a file name starts with `{`), and `@-` reads the questions from stdin, in which case the state goes on the command line:

```shell
anet-typed run winnow:e4b --questions '{"topic":{"type":"choice","criteria":["billing","access","other"]}}' "..."
anet-typed run winnow:e4b --questions @questions.json "..."
cat questions.json | anet-typed run winnow:e4b --questions @- "..."
```

`--ask` asks questions without writing JSON. It can't be combined with `--questions` or `--preset`, and one question takes either `--choice` or `--level`, not both:

```shell
anet-typed run kev --ask "Is a refund requested?" \
  --ask "Which team handles this?" --choice billing="Payments or invoices" --choice technical --choice sales \
  --ask "How upset is the customer?" --level calm --level annoyed --level furious \
  "I was charged twice for order A-104. Refund the duplicate today."
```

**The state** is the rest of the command line. Without one, `run` reads piped stdin:

```shell
cat ticket.txt | anet-typed run laya --preset triage
```

On a terminal without a state, `run` opens a prompt. Type a state and press Enter; wrap several lines in `"""`. Commands:

| Command | Effect |
|---|---|
| `/preset NAME` | Switch to a built-in question set |
| `/set questions FILE` | Use the questions in a JSON file |
| `/show` | Show the model and the current questions |
| `/clear` | Clear the screen |
| `/bye` | Exit (or Ctrl+D) |
| `/?`, `/help` | Help |

## anet-typed serve

Starts the server that the CLI and your applications talk to. It serves the native API (`/api/*`) and the TypeSafe-compatible API (`/v1/*`); see the [API reference](/docs/api). The Linux installer runs it as the `anet-typed` systemd service.

```shell
anet-typed serve
```

You rarely need it: the other commands start the server in the background when it is not running. If a server already runs at `ANET_TYPED_HOST`, `anet-typed serve` says so and exits; stop that one with `anet-typed stop` first to run the server in the foreground.

It is configured with environment variables:

| Variable | Default | Effect |
|---|---|---|
| `ANET_TYPED_HOST` | `127.0.0.1:11435` | Address to bind; the CLI's target |
| `ANET_TYPED_MODELS` | `~/.anet-typed/models` | Model store |
| `ANET_TYPED_KEEP_ALIVE` | `5m` | How long a model stays loaded after its last request |
| `ANET_TYPED_MAX_LOADED_MODELS` | `3` | Models kept loaded at once |
| `ANET_TYPED_MAX_QUEUE` | `512` | Decision requests in flight before `503 QUEUE_FULL` |
| `ANET_TYPED_LOAD_TIMEOUT` | `5m` | How long a model may take to load |
| `ANET_TYPED_DEVICE` | `auto` | `auto` (an NVIDIA GPU when the installer added the CUDA libraries, else the CPU), `cpu`, `cuda` or `cuda:<n>` |
| `ANET_TYPED_THREADS` | unset | CPU threads for each loaded model. Unset: ONNX Runtime's default, and for GGUF models half the CPUs on x86-64, all of them on arm64 |
| `ANET_TYPED_API_KEY` | unset | Require `Authorization: Bearer <key>`; the CLI sends it too |
| `ANET_TYPED_ORIGINS` | unset | Extra browser origins to allow, comma-separated |
| `ANET_TYPED_REGISTRY` | `{{SITE_HOST}}` | Default registry host in model names |
| `ANET_TYPED_LOG` | `info` | Log levels; `debug` logs every request with its status and duration |
| `ANET_TYPED_LOG_DIR` | unset | Log to `<dir>/server.log` instead of stderr (created if missing; appended, never rotated) |

For the systemd service, change them with `sudo systemctl edit anet-typed` and `Environment=` lines. Updates keep that drop-in, but they rewrite `/etc/systemd/system/anet-typed.service` itself, so a line added there is lost. The installer saves a copy of the old file and warns when that happens.

## anet-typed pull

Downloads a model and verifies every layer against its sha256. Pulling a router also pulls every model it routes to. Only the layers this machine needs are downloaded, and interrupted downloads resume.

```shell
anet-typed pull laya
```

To pin an exact version, add the manifest digest that `anet-typed list` shows the start of (`anet-typed show` prints all of it). The manifest is fetched by that digest and checked against it before anything is stored, so the same command restores the same version after the tag has moved:

```shell
anet-typed pull laya:en@sha256:5aec81da05e4eed963612635a6736b8eb551f8fed4bcc88b18d692f287c29ded
```

With a tag, the version is stored under it (`laya:en`). Without one, it is stored under `laya@sha256:<hex>`; `anet-typed list` shortens that name to the digest's first 12 digits, but commands take the full name. They all accept these names: `anet-typed run laya:en@sha256:<hex>` pulls first if `laya:en` is another version.

## anet-typed list and anet-typed ps

`list` shows the models on this machine with their ID, size and when they were pulled. `ps` shows the loaded models, the device they run on (`cpu`, `cuda:0`), the precision and when they will be unloaded.

```text
NAME                ID             SIZE     MODIFIED
laya:latest         b87ca1631b11   11 KB    13 seconds ago
laya:multilingual   ba7a334675b4   684 MB   13 seconds ago
laya:en             bf30e4654e94   854 MB   30 seconds ago
```

## anet-typed show

Prints a model's architecture, parameters, context length, precisions, languages, digest, capabilities and license. For a router, it prints the routes.

| Flag | Prints only |
|---|---|
| `--questions` | The questions built into the model |
| `--license` | The license |
| `--modelfile` | A Modelfile that recreates the model |
| `--parameters` | The parameters, such as a pinned precision |

## anet-typed stop

`anet-typed stop MODEL` unloads a running model once its in-flight requests finish, instead of waiting for the keep-alive to run out.

`anet-typed stop` without a model stops the server at `ANET_TYPED_HOST`, which unloads every model. It stops only a server that you started, with `anet-typed serve` or by running another command. It never stops another user's server, such as the Linux systemd service; stop that with `sudo systemctl stop anet-typed`.

## anet-typed rm and anet-typed cp

```shell
anet-typed cp laya:en my-guardrail
anet-typed rm my-guardrail
```

`rm` also deletes the blobs no other model uses. Removing a router keeps the models it routes to. `cp` overwrites an existing destination.

## anet-typed preset

A preset is a named question set you can reuse with any model: `anet-typed run MODEL --preset NAME`, or `"preset": "NAME"` on [`/api/decide`](/docs/api#presets). Seven are built in. Save your own:

```shell
anet-typed preset create billing-check --questions billing.json --description "Billing, and how upset the customer is"
anet-typed run winnow:e4b --preset billing-check "I was charged twice this month."
```

| Command | Effect |
|---|---|
| `anet-typed preset list` | Built-in and custom presets, with their question ids |
| `anet-typed preset show NAME` | A preset's questions, as JSON |
| `anet-typed preset create NAME --questions FILE\|@FILE\|JSON [--description TEXT]` | Save a custom preset, replacing one with the same name. `--questions` takes the same forms as in `anet-typed run` |
| `anet-typed preset rm NAME...` | Delete custom presets. Built-in presets cannot be deleted |

Names are lowercase letters, digits, `-` and `_`. Custom presets are stored by the server (in `presets/` next to the models), so the CLI, the API and the MCP server all see them. A preset differs from a model made with a Modelfile's `QUESTIONS`: it isn't bound to one model, and it copies nothing.

## anet-typed update

Installs the latest release over this one: it runs the install script again into the same prefix, so models, presets and the systemd service stay as they are.

```shell
anet-typed update --check   # only say whether a newer release exists
anet-typed update
```

A binary that came with the desktop app (the macOS app, the Windows installer, an AppImage, or the .deb and .rpm packages) is updated by installing the new app, and a container by pulling the new image; `anet-typed update` says so instead of changing it.

## anet-typed create

Builds a model from a [Modelfile](/docs/modelfile), for example to bake in a question set, a refit calibration or a pinned precision. `-f` defaults to `./Modelfile`.

```shell
anet-typed create triage -f Modelfile
```
