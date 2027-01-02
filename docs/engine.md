# The anet engine

anet is a Rust workspace in [`engine/`](../engine/), and its crates are in `engine/crates/`.

## Host and trust

| Crate | What it does |
|---|---|
| `anet-host` | Memory and thread budget, idle scheduling, CPU floor check, exact process identity and exit watch |
| `anet-trust` | Signed model store, security log, access control |
| `anet-records` | Encrypted, pseudonymised decision records |

## Model runtimes

| Crate | What it does |
|---|---|
| `anet-explain` | Local GGUF chat runtime: text, images and audio, grammars, JSON-schema answers and tool calls; embeddings and reranking |
| `anet-connections` | Reads the folders and databases a site connects and runs the programs it connects, for a model that looks things up |
| `anet-engine` | Scheduling of requests onto a model's steps, the prefix cache and drafted tokens |
| `anet-media` | Image and WAV decoding for the chat runtime |
| `anet-catalog` | The models a release names, each pinned to its files by digest |
| `anet-gguf` | GGUF header reader, whose bytes the memory measurement works from |
| `anet-decide` | Decision models: IR and ONNX on OpenVINO, on the CPU, GPU or NPU a task names, and tree ensembles on the engine's tree library, on the CPU |
| `anet-onnx` | Guard that refuses ONNX files with external data before the reader sees them |
| `anet-trees` | Tree-ensemble models on the CPU: builds the engine's tree library (`engine/trees`), reads a `.trees` file from memory through a bounded reader, checks it and predicts |

`engine/runtime/lm` (crate `anet-lm`) is the engine's Rust interface to the language-model runtime, and `engine/runtime/lm-sys` (crate `anet-lm-sys`) holds the source of that runtime, which the engine builds.

## Runtimes and hardware

| Runtime | Hardware | How anet runs it |
|---|---|---|
| Language-model runtime (`engine/runtime/lm-sys`) | x86-64 and arm64 CPUs, NVIDIA GPUs through CUDA (Jetson Orin and Thor included) and other GPUs through Vulkan | In the service, or in `anet-worker` when a site asks for a separate process |
| Intel language-model runtime (`engine/lm`) | Intel CPUs, integrated and Arc GPUs, and the Core Ultra NPU | `anet serve --lm-worker` runs `anet-lm-worker` |
| AMD NPU language-model runtime (`engine/npu-lm`) | AMD Ryzen AI NPU (XDNA 2) | `anet serve --npu-lm-worker` runs `anet-npu-lm-worker` |
| Tree library (`engine/trees`) | x86-64 and arm64 CPUs | In the service, through `anet-decide` |
| Decision models on OpenVINO | CPU, Intel GPU and Intel NPU | In the service, on the device a task names; OpenVINO comes as a signed runtime bundle |
| Typed-decision runner on ONNX Runtime (`typed/`) | CPU and NVIDIA GPU | `anet serve` starts `anet-typed`, on the GPU when the site's device setting asks for it |
| NPU card runtime (`accelerators/npu-card`) | Hailo-8, Hailo-8L and Hailo-10H | `anet serve --npu-card-worker` runs `anet-npu-card` for decision models, chat, tools, vision and speech |
| TensorRT language-model runtime (`engine/edge-lm`) | Jetson Thor | Built on its own; `anet` does not start it yet |
| Multi-user language-model runtime (`engine/rack-llm`) | NVIDIA workstation and data-center GPUs | Built on its own; `anet` does not start it yet |

On macOS 15 and later the language-model runtime sends large matrix multiplies of F32, F16 and BF16 weights (prompts, embeddings and reranking, never one token at a time) to Apple's Accelerate, held to the thread that runs them so a model never uses more cores than its thread setting; quantized weights stay on the runtime's own kernels. Each load records this as `matrix_library` in its `model_loaded` event. Older macOS runs without it.

Signed releases ship `anet`, `anet-worker` and `anet-typed` (`engine/scripts/release.sh`), while `anet-lm-worker`, `anet-npu-lm-worker` and `anet-npu-card` are built by their own scripts. The microcontroller runtime has its own pages for the [ESP32 and ESP32-S3](micro-esp32s3.md) and the [STM32F401](micro-stm32f401.md).

## Decision loop and workloads

| Crate | What it does |
|---|---|
| `anet-pipeline` | The decision loop, from task to recorded advice and its explanation |
| `anet-alarms` | ISA-18.2 alarm records from OPC UA snapshots |
| `anet-sensors` | Sensor-pattern task on TSPulse |

## Service, command and client

| Crate | What it does |
|---|---|
| `anet-serve` | Local service: OpenAI and Anthropic chat APIs, tools, embeddings, reranking, tasks, decisions and records; its `anet-worker` binary holds the language models in a separate process when a site asks for it |
| `anet-cli` | The `anet` command: site setup, the service, its install as a capped operating-system service, its signed updates, and the start screen and terminal chat |
| `anet-worker-channel` | The private channel between the service and its workers: the language-model worker and the typed-decision runner |
| `antinet`, `antinet-c` | The Rust SDK and its C interface; see [sdks.md](sdks.md) |

A model stays loaded for two hours after its last request (`serve.keep_alive_seconds`, 7200 on a new site), so a pause in work does not cost a reload, although a request for another model unloads the longest idle one when eight are loaded (`serve.max_loaded_models`), or as many idle ones as it needs when memory is short. A ConfigureAdmin changes the value with `PUT /v1/settings`, and a request may set its own `keep_alive`. When a chat model unloads, the conversations it had stored wait in memory for up to a day (`serve.prefix_park_seconds`, 86400, where 0 keeps none), so its next load with the same settings continues them without reading them again; another model's load frees them first.

How much a model can read at once, its context, follows the model and the machine. A chat model gets the longest of 8,192, 12,288, 16,384, 24,576, 32,768, 49,152 and 65,536 tokens (on a graphics card also 98,304 and 131,072) that it was trained for and that leaves a quarter of the engine's memory for other models. An answer may take half of the context, up to 32,768 tokens. Where models in use hold the memory, the model gets a shorter context for that load instead of being refused. An embedding model, a reranker or a completion model gets 8,192 tokens where that is cheap. `anet show <model>` says what a model is served with, and the listing says whether that follows the machine (`context_follows_the_machine`).

A site sets its own figures with `PUT /v1/settings`, which a personal site takes over its own socket (`curl --unix-socket <site folder>/anet.sock http://anet/v1/settings`): `serve.context_tokens` and `serve.max_response_tokens` for every model, `PUT /v1/models/{name}/limits` for one. 4,096 and 2,048, the figures on a new site, mean that nobody chose; `serve.exact_limits` makes the service take those two as they are as well. `--memory-mib` on `anet serve` bounds all of it. The model that explains a site's decisions, and models on accelerator cards and in the Intel and AMD language workers, keep 4,096 and 2,048.

| On a new site | Limit | Setting |
|---|---|---|
| One request | 32 MiB, 4,096 messages | `max_request_bytes`, `max_messages` |
| Tools in a request | 128, with 16 calls in one answer | `max_tools`, `max_tool_calls` |
| Requests of one program or person at once | 16, and 64 waiting for a model | `max_requests_per_session`, `max_queue` |
| Images and clips in a request | 16; an image up to 20 MiB and 16 million pixels, all images together twice those pixels; sound up to 600 seconds | `max_media_per_request`, `max_image_bytes`, `max_image_pixels`, `max_audio_seconds` |

A chat model keeps what it has read of a conversation in its cache, and with a long context that cache can be larger than the model. `serve.cache_precision` says how it is stored. `full` keeps full precision. `eight_bit` takes about half the memory, so a longer context or a larger model fits, and answers may differ slightly. `automatic`, the default, keeps full precision, and may use eight bits only where a load would otherwise be refused for memory and only for kinds of model whose answers were measured to hold up; no kind is on that list yet. `anet show <model>` states what a load takes either way and how a loaded model's cache is kept, a refusal for memory names the setting when it would help, and the load and explanation records say which one was used. The setting takes effect the next time a model is loaded.

`anet` on a terminal opens a screen that takes the whole terminal and stays current by itself: the machine and the memory in use at the top, a table of the models here, what is loaded with the memory each one holds and the tokens it wrote in the last second, and the downloads and the last actions. One line at the bottom names the keys that act now, and `?` lists every key with the command that does the same in a script. Enter on a model shows what loading it would take and which loaded model would have to go; `c` opens the conversation with it on the terminal's main screen, where the terminal's own scrolling, selection and search work, and `/bye` comes back to the screen; `p` shows the catalog with whether each model fits this machine; `q` leaves and gives the terminal back as it was. Opening the screen makes no site and starts nothing. The screen offers only what the site lets its caller do: the status answer says which of loading, unloading, importing and managing connections the caller may do (`caller_may`), each model in `GET /v1/models` says whether the caller may chat with it (`may_chat`), and a key that would be refused is not shown, with `?` naming what is left out. On an enterprise site `anet --as <person>` opens it after one password; that person's screen keeps one session, a chat opened from it needs no second password, a pull is left to `anet pull --as <person>`, and when the session ends or the password is refused the screen says so and asks nothing more. `anet load <model>` loads a model before its first message, as `l` does on the screen, and never downloads one. `anet chat` with no model opens a prompt under the mark instead: a message goes to the model the service used last (or the only one), `/model <name>` chooses one and downloads it when missing, `/models` lists them, `/serve` starts the personal service, and every other command runs in place as `/<command>` or `anet <command>`, with its own output and Ctrl-C stopping it. Through a pipe a bare `anet` prints the start screen and exits. `anet chat <model>` opens the conversation on one model. An answer on a terminal is drawn as the formatted text the model meant: bold, lists, code between two rules and tables are set without the marks that asked for them, while it arrives; `/raw` prints the last answer as it was sent, and a pipe always gets it so. A download shows one line redrawn in place with a bar, the bytes, the speed and the time left, or a plain line at each tenth when it is not a terminal. The mark and the text are drawn in the terminal's own foreground colour, so they suit a dark or a light theme. Besides that there is one accent, orange, for the panel in focus, the selected row and the keys, and the terminal's own green, yellow and red for what runs, what needs attention and what failed, each beside a word; `NO_COLOR` switches every colour off. A live line shows that the model is working until its first word, reasoning is hidden behind `thinking...` (or shown dimmed with `--think`), and Ctrl-C stops a reply and keeps what was shown. A reply cannot send the terminal a control character: everything but newline and tab is dropped on the screen, while the conversation and any pipe or file keep the text as the model wrote it. A pipe, a file, `NO_COLOR` or `TERM=dumb` gets plain text.

`anet setup` chooses where a new site's language models run (`serve.device`): a CUDA build that finds a discrete NVIDIA card with a new enough driver starts the site on the GPU, and every other build starts it on the CPU. Setup says which it chose and why, and a ConfigureAdmin changes it with `PUT /v1/settings`.

## Tool calls

An app sends the tools it offers with a request, and the model answers in text or asks for one of them to be called. This works on `/v1/chat/completions`, `/v1/messages`, `/v1/responses` and `/api/chat`, whole or streamed.

A model that was trained to call tools is given them, and is read, in its own format, which its file carries in the chat template. `anet show <model>` says so on the line `tool calls`, and `GET /v1/models` in `has_own_tool_format`. Any other language model is given the tools in one format the engine supplies.

- While `tool_choice` is `auto`, the model writes freely until it starts a call, and from there it can only write a call to one of the offered tools. With `required` (`any` on `/v1/messages`) or a named tool, the call is started for it as soon as its thinking ends.
- Some models, such as Qwen3.8, Nemotron 3, DeepSeek V4 and Gemma 4, may start a call before they finish thinking. The call ends the thinking there and reaches the app like any other.
- Every call is checked against the request's tools and the tool's own schema before it is sent. A call that does not pass ends the request with an error and is never passed on. References inside a tool's schema (`"$ref": "#/$defs/..."`) are followed.
- In a stream, text and reasoning arrive as they are written and each call arrives whole. An answer that reaches `max_tokens` inside a call ends with `length` and carries the text before it, without the unfinished call.
- An app that does not say how many calls it allows gets up to `serve.max_tool_calls` (4 on a new site) from a model with its own format, and one from any other. The answer ends in `tool_calls` with the last call the app allows; a further one is left out.
- A stop string ends the answer's text and never cuts a call's arguments.
- Text in a tool, a call or a result that spells one of the model's own markers is refused with `tool_marker_in_tool_text`, because the model could not tell it from a real call.

## Connections

`anet connect ~/Documents/notes` lets a model answer from the files in a folder, notes and source code alike, and `anet connect shop.db` from a SQLite database. After that, ask as you always do, with `anet run` or from a program that uses an [antinet library](sdks.md): the model looks things up itself while it answers, and the program needs no change. `anet connections --for-apps on` does the same for the apps at `http://127.0.0.1:11434`. It is off on a new site, because a program in a sandbox or a container counts as yours at that address and could then ask about those files too.

```
$ anet connect ~/Documents/notes
$ anet run qwen3:4b "How much is the deposit for my flat?"
The deposit is 2,280 euros, returned within 60 days of moving out.

Sources:
  notes: flat-lease.txt (lines 1 to 13)
```

- A program that speaks the Model Context Protocol over its input and output is connected in the same way, on Linux and macOS: `anet connect letters -- letters-server ~/Documents/letters` starts it, shows its tools and connects it under the name `letters`. It runs without the network and reads only its own files and the places its command names; `--read <path>` names another. A model is offered the tools that the program marks as only reading, and no other.
- You approve a program as it is: its command, the files named in it and its tools. When one of them changes, no model can use it until `anet approve <name>` has shown you what is different and you have said yes. A program starts when a question first needs it and ends after five idle minutes, with everything it started.
- `anet connections` lists what is connected, who may use it and anything that is wrong with it. `anet disconnect <name>` ends one and changes nothing in it.
- On a personal site a connection is for you and the apps that run under your computer account. On an enterprise site an administrator connects a folder and names who may use it with `--for`, or `--for everyone`; nobody else's answers read from it, an administrator's included.
- A model only ever reads. In a folder it searches and reads every file that holds text, whatever its name, also text that a Windows program saved as UTF-16; it never reads hidden files and never follows a link that leads out. A function is found by any part of its name, so `readText` answers a search for "text". A word is found in its other forms too: a search for "dog" finds "Dogs", "city" finds "cities" and the Turkish "kitap" finds "kitabı", by the rules of fourteen languages in Latin letters, and "kopek" finds "köpek" when it was typed without its marks. The word as it was typed counts most. Chinese, Japanese and Korean words are found inside a sentence. Not found are words that change inside or have an irregular form, such as "children" for "child", a part of a longer word, such as "Kaution" in "Mietkaution", and a word inside a sentence in Thai, Lao, Khmer or Burmese. When no file holds any of the words, the model is told which ones were looked for and that it can read the files themselves. In a checkout a search passes over what the `.gitignore` files name, such as build output and downloaded packages, so a whole project can be connected as it is. These rules only order what is searched: a file they name is still read when a question names it, so they are no way to keep a file from a model. In a database it lists the tables and runs one reading query at a time, in a process of its own that can reach nothing but that database.
- PDF files in a folder are read too, whatever their name, and the sources under an answer name the pages: `lease.pdf (pages 3 to 4)`. anet reads them ahead, one after another, when the folder is connected and when the service starts, so a question never waits for them; `anet connections` shows how many are read and how many were left out and why, and a model that searches is told the same. Each file is opened in a process of its own that can open nothing else and reach no network, within 20 seconds and 512 MiB. The text stays in memory, up to 256 MiB for the site, and is never written to disk. A file that is locked with a password, damaged, or holds only pictures of text is left out with that reason. Words in Arabic and Hebrew may come back with letters out of place, and the answer's model is told so with the pages. A PDF is read and never changed. This works on Linux and macOS.
- A model is told what a folder holds before it decides to look: how many files it can read, which kinds most of them are and the names at the folder's top. So a folder can be connected in the middle of a conversation and asked about in the next message. anet's chat makes that sure on every model: after a `/connect` in an open conversation it puts one line before the next message, which the model reads and the screen does not show, such as `[anet: the folder "notes" has been connected to this conversation since the last answer. Its tools can be called now.]`. An app that keeps a conversation and connects something in the middle of it writes the same line before its next message, since a model that has just said it had nothing to go on may otherwise say so again. Every first search of an answer begins with the start of the folder's own `README`, so "explain this project" is answered from the file that says what the project is, and that file stands among the sources.
- An answer that read something carries `evidence`, which the engine writes from the calls it ran and never from what the model says: the connection, the call, the file and lines or the query and row count, and a SHA-256 of what the model was given. It is on the answer object, and in a stream on the chunk with the finish reason (`/v1/chat/completions`), on `message_delta` (`/v1/messages`), in `response.completed` (`/v1/responses`) or on the object with `done` (`/api/chat`).
- A request that brings its own tools, sets `tool_choice` to `none` or asks for a response format is answered without connections, so an app that runs its own tools works as before.
- Connections need a model with a tool format of its own, which `anet show <model>` states. An answer always says when its model could not be offered a connection: `anet run` and the chat print one line under it, such as `Not read: notes, because this model has no tool format of its own.`, and the answer carries `connections_not_offered`, at the places where `evidence` stands, with each connection and the reason: `no_tool_format`, `no_room` when the model's context has no room left beside the conversation, or `text_not_taken` when the model cannot take the text of the connection's tools. An answer may take sixteen rounds of look-ups and five minutes for them together, and then the model answers from what it has.
- With many connections a request offers the model eight tools at most, the ones that fit the question and one that searches the rest (`serve.max_offered_tools`).
- The security log records every connection added, changed and removed, and every look-up with its caller, size, time and outcome, with digests in place of what was asked and read.

## Questions over a table

Paste a table into a message and ask about it. The engine finds the table, and the model answers with a query that the database works out, so that counts, sums and comparisons do not rest on a small model reading rows. Nothing has to be connected, and the app needs no change.

```
Site;Date;Cost
Izmir;03.04.2026;€3.10
Ankara;13.04.2026;€4.20
...

What did we spend after 10 April, and at which site the most?
```

- **What counts as a table.** At least six lines, a header and five rows, with the same number of columns, separated by tabs, semicolons or commas or written in Markdown. Every column needs a name of its own. A table with a line that does not fit, or with more rows of its kind behind a blank line, is left as text, because a figure from a part of a table would be wrong. Empty rows do not count. The message itself is never changed.
- **How columns are read.** A column holds numbers or dates only when every value in it does, and a shared sign or unit such as `€`, `%` or `kg` is left out. Dates become `YYYY-MM-DD`, with their time behind them if they have one, and `-` and `n/a` count as empty. Numbers with a leading zero stay text. Where a column could be read in two ways, such as `1,234` or `03/04/2026` throughout, the model is told that it cannot be used and does not guess. Text is never added up: a query that tries is refused, and the model is told why. A last row that adds up the others is left out of the query, and one that is only headed as a total stays in and is described as such.
- **When it applies.** The model needs a tool format of its own, which `anet show <model>` states, and room in its context for the table and its description. How large a table may be, and how many there may be, follows from that context. A request that brings its own tools, sets `tool_choice` to `none`, asks for a response format or allows fewer than 128 tokens for the answer is answered from the text as before.
- **What you can check.** The answer carries `evidence` as it does with a connection, under the name `this conversation`: each statement, the number of rows it gave, and `totals_left_out` where a row of totals was not counted. A model can still write a wrong question, so read the statement where a figure matters.
- **Where it runs.** Each statement runs in a process of its own that holds the table in memory, opens no database and writes no file. The security log records each query with digests and never a cell.
- `serve.query_tables` set to `false` (`PUT /v1/settings`) switches it off for the site.

## Coding agents

`anet code claude [model]` starts the Claude Code you have installed, and `anet code codex [model]` the Codex, in the current folder and terminal, on a model this site serves. `anet code` alone lists the agents and whether each is installed. A signed release starts an agent only once a local model has been recorded as finishing a coding task with it, which is so for Claude Code with `qwen3:4b` on an Apple M4 with 16 GB of memory, computing on its GPU: it cured a failing test in 3 of 4 runs, in 13 to 21 minutes each, and the fourth did not end within 30 minutes. It is also so for Codex with `gpt-oss:20b` on an Intel Core i5-11400H laptop with 24 GB of memory for Linux, computing on 6 threads of its CPU and without a network: it cured the same test in 5 of 5 runs, in 10 to 16 minutes each. What follows `--` goes to the agent as it is, as in `anet code claude qwen3:4b -- -p "Fix the failing test"`.

- Without a model the command takes the largest one here that has a tool format of its own and fits. A named model that is not here is downloaded first, as `anet chat` does.
- The model gets the largest context of 65,536, 49,152 and 32,768 tokens it was trained for and the engine's memory holds, or the one `--context` names, and answers of at most an eighth of it. These limits are the model's own (`serve.model_limits`) and stay until `anet code --reset <model>`; `anet show <model>` states them, and other models keep the site's. Codex needs at least 49,152 tokens, because what it keeps after summarising a conversation would fill a smaller context again.
- On an enterprise site an administrator does this once for a model with `anet code --prepare <model> --as <administrator>`, and the account that runs the agent is added with `anet program add`.
- None of the agent's configuration files is changed. Claude Code's settings for the run are in a private file that goes when it ends, and Codex gets its as arguments and the key as a variable, so starting the agent without `anet code` works as before.
- While it runs, the command listens on a port of `127.0.0.1` with a key made for that run, and passes on only chats for the one model, and for Claude Code token counts, as your own account.
- Where the site computes on the CPU or the context is below 49,152 tokens, the agent starts with less, which leaves the prompt short. Claude Code gets its tools for running commands and reading, editing and finding files; name others with `-- --tools <names>`. Codex goes without its sub-agents and goals; switch one on with `-- --enable multi_agent` or `-- --enable goals`.
- The agent is another maker's program with its own network access, and arguments that would send its requests elsewhere are refused: `--settings` for Claude Code, and `--oss`, `--cloud`, `--remote`, `--search` or another `model_provider` for Codex.
- Codex is looked for on the `PATH`, then on macOS inside the ChatGPT app in your own `Applications` folder or `/Applications`, and the command says when it does that. It runs with the reasoning effort `high` unless your arguments name another. `codex exec --output-schema` does not work with it, because a request may not ask for a schema and offer tools at once.
- A conversation that outgrows the context is refused instead of losing its oldest turns. Claude Code then summarises it and goes on. Codex would end its task, so it is set to summarise once the conversation fills five eighths of the context, and to cut one tool output at a sixteenth. Any caller of `POST /v1/messages` gets the same with the header `anet-long-conversation: refuse`: the answer is 400 with `prompt is too long: <tokens> tokens > <context> maximum`. `POST /v1/responses` takes the same header, refuses once there is no room for the whole `max_output_tokens`, and names the error `context_length_exceeded`.
- `POST /v1/responses` returns what the model thought as `reasoning` items to a request that carries `reasoning`, and takes them back in its `input`. Tools of type `namespace` are taken, and a call to one names the `namespace` and the `name` apart.
- The command never cuts another caller's answer: a model that is answering and would have to be loaded again with a longer context is left as it is, and the command says so. `POST /v1/models/unload` takes `"only_when_idle": true` for the same.
- A file that spells one of the model's control tokens, such as a chat template, ends the conversation with a refusal once the agent has read it.

## Code completion

A code editor sends the text on both sides of the cursor and shows what the model writes between them. `anet editor` opens an address for editors and prints what to enter in each of them.

| Route | Request |
|---|---|
| `POST /v1/completions` | `prompt`, and `suffix` for the text after the cursor. Without a `suffix` the prompt is read as it is written, with no chat template and no system text |
| `POST /api/generate` | `prompt` with `raw: true`, or with a `suffix` that is not empty |

- **Fields.** `/v1/completions` applies `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `suffix`, `stream` and `stream_options.include_usage`. It writes 16 tokens when `max_tokens` is absent, as the API it follows does, and always takes the likeliest token when `temperature` is absent, since code gains nothing from chance. A field that would change the answer and is not applied is refused by name, while one that is `null` or has the value that changes nothing is accepted. Up to 16 stop texts of 64 bytes are taken.
- **Limits.** An answer limit above the one the site allows is lowered to it, and an answer that reaches it ends with `length`. A prompt that leaves no room for an answer in the model's context is refused with the figures, and nothing is cut from it. A long answer beside chats that cannot be paused may end with `length` where the context is full. A session may have eight completions in progress, counted apart from its chats.
- **Loading ahead.** An empty prompt loads the model and answers with no text. A `max_tokens` of 0 reads the prompt and keeps it, so that the completion after it starts sooner.
- **Which models fill in.** A model needs the marks of a fill-in-the-middle format in its vocabulary and a statement that it was trained on them, because many chat models carry the marks and answer nonsense. The statement comes from the site's setting, the release's catalog or the names in the model's file, in that order. `anet show <model>` says whether a model can fill in and why not, `/v1/models` says it under `text_completion`, and `/api/show` lists the capability `insert`. A model that cannot is refused with `model_cannot_fill_in`; the `suffix` is never ignored.
- **A model whose file does not say it.** Its owner can: `serve.infill_formats` in the settings (`PUT /v1/settings`) maps a stored model's name to one of `qwen-coder`, `granite-4`, `codegemma`, `starcoder2`, `granite-3.3`, `deepseek-coder` and `code-llama`.
- **Prompts an editor builds itself.** In a raw prompt the marks are read as marks and everything else as text, so another control token in a file stays text. A raw prompt that holds no mark and spells a control token is refused, since it is a chat prompt sent to the wrong route.
- **Code models in the catalog.** `anet pull qwen2.5-coder:1.5b` (1.0 GB) and `anet pull qwen2.5-coder:7b` (4.7 GB) are made for completing code and are not offered for chats. Without a GPU, take the 1.5B; the 7B is meant for one. Measured on a mini PC with a Ryzen 5 4500U, 8 GB of memory and no GPU in use, after a few typed characters:

  | Model | Prompt, and how much of it is after the cursor | First text, median | Line finished, median | Line finished, 95 of 100 |
  |---|---|---|---|---|
  | 1.5B | 512 tokens, 64 | 0.8 s | 1.2 s | 2.0 s |
  | 1.5B | 1,024 tokens, 205 | 2.2 s | 2.7 s | 3.2 s |
  | 7B | 512 tokens, 64 | 3.4 s | 5.5 s | 8.1 s |
  | 7B | 1,024 tokens, 205 | 10.2 s | 12.0 s | 15.2 s |

  Nearly all of the wait is for the text after the cursor, which is read again each time. On a machine without a GPU, set the editor to send little of it.
- **Models without a chat template** load and complete text. They are not offered for chats, and a chat sent to one is refused with the reason.
- **Beside a chat.** A model whose vocabulary holds such marks keeps room for one completion beside the site's chats, and a completion is answered first. When it does not fit beside a running chat, the chat pauses, also in the middle of its answer, and it goes on from where it stood once the completion is done. Where the model has a sliding attention window or a recurrent state, a chat that has begun its answer keeps its place in the context, so the completion waits for it.
- **Typing on.** The prompt of a completion is kept, also when the editor drops the request, so the next one reads only what was typed and the text after the cursor. On a model that also chats, completions share a quarter of the memory in which the model keeps what it has read, about 1,000 tokens at the default context. Of a longer prompt only the beginning is kept, and the rest is read again each time. While chats leave the rest of that memory free, completions use it too, so several files completed by turns are each read on from what was typed as long as they fit, and a chat gets that room back when it needs it. Once chats fill their part, one long prompt can take the place of another file's, also another person's, and that file is then read from its start again. The same can happen after a long chat has paused for a completion. A model with a sliding attention window or a recurrent state reads its prompt again each time.
- **Names.** On both routes a catalog model answers to its name with the colon or with the dash of the store.

Prompts and completions are never written to a log.

## Reranking

`POST /v1/rerank` (also `POST /rerank`) scores each document against a query with a reranker and answers best first, in the request and answer shape retrieval tools already use for reranking:

```json
{"query": "How often is the oil filter replaced?", "documents": ["Replace the oil filter every 1,000 hours.", "The frame is welded steel."]}
```

```json
{"object": "list", "model": "qwen3-reranker-0.6b", "results": [{"index": 0, "relevance_score": 0.9992, "truncated": false}, {"index": 1, "relevance_score": 0.0, "truncated": false}], "usage": {"prompt_tokens": 41, "total_tokens": 41, "truncated_documents": 0}}
```

`relevance_score` is the probability, between 0 and 1, that the document answers the query: the logistic function of a cross-encoder's logit, or a Qwen3 reranker's probability of "yes", so thresholds mean the same on every reranker. `model` may be left out when the site holds one reranker. `top_n` keeps the best results, `return_documents` puts each document's text in its result, and a request holds at most 1,000 documents. A document too long for the model is cut from its end to fit and its result says `truncated: true`; `max_tokens_per_doc` cuts shorter, and `truncate: false` refuses such a document instead, naming it. Reranking needs the same permission as embeddings (`Embed`). From the command line, `anet rerank <query> <document>...` prints the scores.

A reranker is a GGUF model with role `reranking`. `anet import` and `anet pull` give that role on their own to a file that declares rank pooling or carries a scoring head, and `anet pull reranker` fetches one the release has checked against its publisher's own scores: Qwen3-Reranker-0.6B, which ranks technical questions, code, contracts and scientific text best of the rerankers the catalog holds. It is stored as `qwen3-reranker-0.6b`, and requests name it so; `reranker` is only a name to pull by. Pull `bge-reranker-v2-m3` instead for less memory (1.84 GB against 2.36 GB at the default context) or less time on a processor, and try it where passages are in languages other than English, since published figures disagree on which of the two is better there. A reranker file is usable when its scoring head (`cls.output`, or `cls` for a one-layer head) has one output, or is the yes and no rows of a Qwen3 reranker; some published conversions leave the head out and are refused at import with that reason. A pair is written in the model's own format, its `rerank` template when the file has one, and a document or query that spells one of the template's control tokens is refused, so text cannot steer the pair.

## Metrics

`GET /metrics` answers in the Prometheus text format, so any Prometheus-compatible scraper reads it with no exporter. It needs the same permission as `GET /v1/status` (`ReadModels`), so a scraper on another machine connects through the network listener with a program certificate:

```yaml
scrape_configs:
  - job_name: anet
    scheme: https
    tls_config: { ca_file: site-ca.pem, cert_file: scraper.pem, key_file: scraper-key.pem }
    static_configs: [{ targets: ["anet-host:8443"] }]
```

On a personal site the owner reads them over the site's socket, `curl --unix-socket <site folder>/anet.sock http://anet/metrics`; the address for apps does not answer them.

| Metric | Type | Labels |
|---|---|---|
| `anet_requests_total` | counter | `route` (the route's template, or `unmatched`), `status` |
| `anet_request_duration_seconds` | histogram | `route`; a streamed answer counts the time to its head |
| `anet_prompt_tokens_total`, `anet_cached_prompt_tokens_total`, `anet_completion_tokens_total` | counter | `model` |
| `anet_time_to_first_token_seconds` | histogram | `model`; from the service taking up a chat request to its first answer token |
| `anet_model_loads_total` | counter | `model`, `outcome` (`loaded`, `refused`) |
| `anet_model_unloads_total` | counter | `model`, `reason` (`idle`, `requested`, `making_room`, `stopped`) |
| `anet_requests_waiting`, `anet_requests_in_flight`, `anet_model_loaded` | gauge | `model` where named |
| `anet_memory_budget_bytes`, `anet_memory_reserved_bytes`, `anet_threads`, `anet_uptime_seconds` | gauge | |
| `anet_build_info` | gauge | `version`, `profile` |

Labels hold only route templates, statuses and the names of models in the store: never a prompt, an answer, a person or a program.

## Personal and enterprise sites

A site is personal or enterprise. `anet setup`, or the first `anet chat` (also `anet run`) or `anet pull` on a machine with no site, creates a personal site: its one person, the owner, may do everything and is never refused a permission. The owner signs in only as the computer account that created it, through a binding with no password behind it, and its service listens on a socket in the site's home, uses three quarters of the installed memory, computes at normal priority and may pull models (`serve.allow_pull`). `anet setup --enterprise` creates a site with a first administrator, who may do everything, and a password, the auditor keys handed out once, half of the installed memory, the idle compute class and pulling turned off. Run on a personal site, it turns that site into an enterprise one and keeps its models, logs and records, and it is the only step that changes a site's profile. `--memory-mib` replaces the share on either kind of site. On Linux both shares are taken of the memory limit around the service where that is lower than what is installed: a container's (`docker run --memory`), a systemd unit's or that of any group above them that the service can see. The service's log then names the limit and its file. A container does not see a limit set on a group above it, so give the amount with `--memory-mib` there.

Models compute on all cores but one, so that a core stays free for other software, and `--threads` names a smaller number. On Linux a container's limit on processor time counts in whole cores, so `docker run --cpus 1.5` gives one. Where there is only one core, a personal site takes it with one thread, and so does the service that `anet service install` sets up on Linux. Any other site started by hand, and the service on Windows, ask first: `--threads 1` allows them to share the core.

What other software keeps of a shared core follows from `serve.compute_priority`. It is `normal` on a new personal site and `idle` on a new enterprise site, a personal site that becomes an enterprise one keeps what it had, and `PUT /v1/settings` changes it for the language models loaded afterwards. At `normal` a model takes an equal part of the core. At `idle` it gives way to programs on the same core in the same container or service, and hardly to those in another. The setting does not cover imports, the loading of a model, typed-decision models and the workers for Intel, AMD and accelerator cards, which compete like any other program. The service installed on Linux gives way as a whole to every program outside it, whatever it is doing: it stands beside systemd's slices and not in `system.slice`, so limits set on that slice do not hold it, and its own do. A service installed by an earlier release gets this place when `anet service install` is run again. In a container with a limit on processor time, the programs outside it are protected by the limit, and those inside share it equally at either setting.

On an enterprise site, everyone else is added while the service runs, with one command each:

```bash
anet person add maria engineer --as admin
```

```bash
anet program add line-monitor --account monitor --as admin
```

| Role | May |
|---|---|
| `operator` | chat, embed, ask for decisions, read their explanations and act on them |
| `engineer` | add, load and replace models, change thresholds, read the records, chat and ask for decisions, but not act on them |
| `admin` | everything, people, programs and settings included |

`anet person role <name> <role>...` replaces the roles a person has. A program is known by the computer account it runs as, so it needs no key and no password. A refusal names the role that is missing and the command that gives it. A site that must separate duties gives the standard roles by name (Observer, Operator, Engineer, Supervisor, ConfigureAdmin, SecurityAdmin) in the same commands. The routes behind them, `/v1/people` and `/v1/programs`, answer on the site's own socket or pipe only. An administrator of a site created by an earlier release holds SecurityAdmin alone, and gets the rest with `anet person role <name> admin`.

A command that needs a personal site's service starts it in the background. When a newer build of `anet` finds an older one still running that way with nothing in progress, it stops it and starts its own. `anet stop` ends the service after the requests in progress; `POST /v1/service/stop` does the same over the site's own socket or pipe, never over the loopback port or the network, and only on a personal site.

`DELETE /v1/models/<name>` removes a model with every stored version of it, unloading it first. It needs the permission to import models, and refuses a model that is answering a request or that a task is pinned to.

`anet pull <name>[:<tag>]` takes a model from the signed catalog compiled into the release, and `anet pull hf.co/<owner>/<repository>[:<label>]` takes any public GGUF file, pinned to the repository's current commit. The label is a precision such as `Q8_0`, a file or a folder, also inside other folders, and `:<folder>/<label>` names the folder where several match. The command downloads over HTTPS (trusting the operating system's certificate store) and hashes as it writes, asks for room on the disks and for the site's import limit before it downloads, asks the service, with the headers alone, whether the model fits its memory budget before the rest is downloaded, picks a dropped connection up again by itself, continues a pull that was stopped, and fetches nothing when the store already holds the same files. It refuses a file whose size, SHA-256 or GGUF header is wrong, and sends it to the service, which checks it again, refuses a model larger than its memory budget, signs it and logs the pull with its source and digest. The service itself never opens a network connection. A model is stored as `name-tag`, and an app's `name:tag` and `name:latest` reach it under that name.

**What a model takes.** The engine does not estimate this. It has the language-model runtime set the model and its context up from the headers of the files, without reading a weight, and add up what it would take on this machine. That happens in a short-lived process of its own, so a file the runtime cannot cope with costs one refusal and never the service. The figures are kept while the service runs. `GET /v1/models` states them in `estimated_bytes`; a model that is not measured within three seconds, or not yet because the models in use fill the engine's memory, is listed without it and without what follows from it, such as a context the machine has room for, and has it at a later request. A program asks about a model that is not stored with `POST /v1/models/fit`. Its body starts with a JSON description, whose length the request header `x-anet-model-header-bytes` gives, as at `POST /v1/models/import`: `name`, `files` with the `header_bytes` and `file_bytes` of each file, and optionally one `drafter` or `projector`. The headers follow in that order, and the answer says in `fits` whether each does, with the reason where it does not. `fits` is null while the models in use leave no room to measure another one; such a model may be stored, and its load judges it.

**Drafters.** A catalog model may name a drafter for the kinds of machine on which the two were measured to answer faster together: a small second model that writes ahead while the model checks every token, so the answers stay the model's own. `anet pull` brings it along and stores both as one signed model. Where the drafter does not fit beside the model in the memory budget, or the disk has no room for it, the pull goes on without it and says how much is needed and how much is free. It also goes on when the drafter cannot be downloaded, and the next pull tries again. A model that was stored without its drafter gets it at the next pull as a new version. A model that is loaded answers from the version before until it is loaded again, and that version stays in the store until it is removed. A program does the same with `POST /v1/models/import/drafter`, which takes the digest of the served bundle, the drafter's size and its source, and then the drafter's bytes. `anet pull <model> --no-drafter` brings the model alone, and `anet import <model> --drafter <file>` adds one of your own. No drafter is brought or loaded where models run in worker processes, where the model's cache is in eight-bit cells, or where `serve.draft_tokens` is 0, which switches all drafting off. A drafter is the first thing freed when another model needs the memory. `GET /v1/models` shows under `drafter` the drafter's digest and the room there is for one. `GET /v1/status` gives the free space of the store's disk (`store_free_bytes`) and the largest import the site takes (`model_max_import_bytes`), and shows for each loaded model its drafter's kind, digest and state (`waits_for_a_context`, `loaded`, `left_out` or `freed`, with the reason), how many tokens were drafted and accepted in the answers that have ended, and how drafting stands with the caller's own chats and text completions (`in_use`, `stopped` or `not_judged`).

The engine drafts without a second model as well, from words that the prompt or the answer already holds. It does not for models with a recurrent state, such as Qwen3.5 and Qwen4; of those only the LFM2 and LFM3 families draft. Every word of an answer is the model's own choice, drafted or not. Two answers to the same question can still part where two words are nearly as likely: how many tokens the engine computes at once, for one request or for several, changes the last digits of the scores, and that settles such a tie. What another request says changes nothing.

A larger model is often published in several GGUF files named `<model>-00001-of-00003.gguf` and onwards. `anet pull` takes every part of such a model, and `anet import <first part>` takes the parts that sit beside the first one. Each part's size and SHA-256 are checked, and the parts are checked to be one model in order, before the model is signed and stored as one model whose files are each listed, verified and loaded like a single file. A model that is published as raw pieces of one file, `<model>.gguf.part1of3` and onwards, is joined while it downloads, with no second copy on the disk. The command and the service each check every piece against its published SHA-256.

**Projectors.** A model that sees images or hears audio needs a second file, its projector. `anet pull hf.co/...` brings the one published with the model, the nearest in precision, and stores both as one signed model. A model that was stored without its projector gets it at the next pull as a new version, and the version before it stays in the store until it is removed. Before a projector is stored, and before one is loaded, the runtime sets it up from the start of its file beside its model, in a process of its own, so a file it cannot open is told with the reason and never stops the service. A stored model whose projector does not open is refused when it is loaded; `anet rm` and then a pull with `--no-projector` bring the model without it. The pull goes on without the projector and says why when this release cannot open it, when it does not fit the memory budget or a disk, when it cannot be downloaded, or when the names do not say which of several belongs to the model; the model then answers text only. `anet pull <model> --no-projector` leaves it out, and `anet import <model> --projector <file>` adds one of your own. A program does the same with `POST /v1/models/import/projector`, which takes the digest of the served bundle, the projector's size and its source, and then the projector's bytes.

The quantisation in a hub reference is the end of the model's file name, such as `Q4_K_M` or `UD-Q4_K_XL`, or of the name of the folder it lies in; without one, `Q4_K_M` is taken, or the repository's only model. Where several files have one quantisation the pull is refused and names them, and the whole name of the file or folder picks one: `hf.co/<owner>/<repository>:<file name without .gguf>`. Draft models and importance matrices published beside a model are pulled only that way, or from a repository made for drafts.

A personal site also answers apps built for a local model service on `127.0.0.1:11434`: `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/show`, `/api/ps` and `/api/version`, and the `/v1` routes that chat, complete, embed, rank and list models, translated into the engine's own routes and bounds. The kernel's table of connections names each caller's account, so no key is sent, and a request naming another host, or coming from a web page of another site, is refused with 403. Every other route, such as the settings, the stored models, the records and `/metrics`, is refused there with `only_models_on_local_address`, because the kernel names the owner's account for a program in a sandbox or a container as well. A model answers to its catalog name with the colon on every route, `qwen3:4b` for `qwen3-4b`. A request option the engine does not apply is refused by name, while `num_ctx`, `num_batch`, `num_gpu`, `main_gpu`, `num_thread`, `use_mmap`, `use_mlock`, `low_vram` and `numa` are accepted without effect, since the site's budget sets them for every caller.

`anet editor` opens one more address on a personal site, `http://127.0.0.1:11435` or the port `--port` names, on every system, for programs that send an API key. It prints the address and, the first time, a key; the site keeps only the key's SHA-256. The address answers `/v1/completions`, `/v1/models`, `/api/tags`, `/api/show` and the completions of `/api/generate` to requests that carry the key as a bearer token and come from this machine under the address's own name and from the owner's computer account. It prints what to enter in Continue, Zed, Tabby, Twinny, minuet and llama.vscode for the model you name, or for the one in the store that completes code. It stays on when the service starts again, `anet editor --new-key` replaces the key and `anet editor --off` closes the address, both at once for open connections too. The security log records each of these, and refused requests as one count a minute.

## The values an answer is drawn with

A model is run with the values its maker advises for it, such as its temperature, unless the request or the site says otherwise. Each value is taken from the first of these places that states it: the request, the site's values for the model, Antinet's catalog, the model's file, and last Antinet's own values. A request that names a temperature alone therefore keeps the maker's other values.

`anet show <model>` states the values on the line `answers with` and says where each comes from, and on the line `not thinking` those for an answer without thinking, where the maker advises others for that. `GET /v1/models` and `/api/show` state the same under `sampling`.

| Value | Bounds | Antinet's own |
|---|---|---|
| `temperature` | 0 to 2; 0 takes the likeliest word each time | 0.8 |
| `top_p` | above 0, at most 1 | 0.95 |
| `top_k` | 0 to 1000; 0 takes no words out | 40 |
| `min_p`, the smallest probability beside the likeliest word's | 0 to below 1 | 0 |
| `repeat_penalty`, for words of the prompt and the answer | 1 to 2 | 1 |
| `presence_penalty`, for words already in the answer | 0 to 2; -2 to 2 in a request | 0 |
| `frequency_penalty`, in a request only | -2 to 2 | 0 |
| `repeat_last_n`, how many tokens the penalties look back over | -1 for the whole context, or 0 to 32,768; 0 switches them off | -1 |

- **In a request.** `/v1/chat/completions` reads all of them, and `repetition_penalty` as another name of `repeat_penalty`. `/api/chat` reads them among its `options`. `/v1/messages` takes `temperature`, `top_p` and `top_k`, and `/v1/responses` the first two, which its answer states. A value out of bounds is refused with the name of its field. At temperature 0 only the penalties the request itself names are applied.
- **For a site.** A ConfigureAdmin sets the values of one model with `PUT /v1/settings`, under `serve.sampling_values`, such as `{"qwen3-4b": {"temperature": 0.8, "top_p": 0.95, "top_k": 40}}`, and removes them by leaving the model out. Each change is written into the security log with the model and the values.
- **From a file.** Antinet reads the keys `general.sampling.temp`, `top_k`, `top_p`, `min_p`, `penalty_repeat` and `penalty_last_n`. A value out of bounds is left out and named by `anet show`, as are the keys of steps Antinet does not apply.
- **On a card or a language worker** a model is given a temperature, `top_p` and `top_k`. `anet show` names the maker's other values as not applied there, and a request that names one is refused.
- **Text completion** without a conversation keeps its own defaults, described under "Code completion".

## Thinking budget

A model whose thinking `anet` can read (see "Reasoning apart from the answer") always leaves room to answer, whether it thinks in `<think>` blocks, in channel messages or between marks of its own: once its thinking has taken three quarters of the tokens the answer may take, the engine ends it with the model's own marks and the model goes on to its answer. The tokens the answer may take are `max_tokens`, or what the context leaves after the prompt where that is less. An answer whose thinking ends by itself before that is not changed, unless it would end there without a word: after its thinking, however that ended, an answer goes on until it holds text or a call. An answer after thinking that was cut short can be wrong, so give a hard question a larger `max_tokens`.

A request can also set the limit itself:

| API | Field | Budget |
|---|---|---|
| Anthropic Messages | `thinking: {"type": "enabled", "budget_tokens": N}` | N tokens |
| Anthropic Messages | `thinking: {"type": "disabled"}` | 0 |
| OpenAI Chat Completions | `thinking_budget_tokens: N` | N tokens |
| OpenAI Chat Completions | `reasoning_effort` | `none` and `minimal` 0, `low` 64, `medium` 256, `high`, `xhigh` and `max` only the three quarters above. `low` and `medium` set no number for a model that thinks in channel messages or between marks of its own and whose chat template tells it the effort, since it follows that |

A budget of 0 switches thinking off, so the model's chat template is told as well: it is given `enable_thinking: false`, unless the request sets that itself in `chat_template_kwargs`. Where the template does not read the setting, the engine ends the thinking as soon as it begins.

A request that says nothing of thinking leaves it to the model's own chat template, with tools on offer as without: a model whose template thinks only where it is told to answers at once, until the request sets `enable_thinking: true`, an effort or a number of tokens.

A budget is at most the request's `max_tokens`, and any other value is refused with 400 naming the field. A `max_tokens` above the model's own limit (`serve.max_response_tokens`, or the limit set for that model) is lowered to it, and a budget in tokens then takes at most three quarters of the answer. Otherwise a budget in tokens stands as you name it, up to the whole answer; a budget by effort is also held to the three quarters. `/v1/responses` and `/api/chat` have no field for a number of tokens. An answer cut at the limit ends with `length`. A worker without the engine's own token choice, such as an NPU card, refuses a budget by name. With a budget, an answer has at most one `<think>` block: once the block is closed, or the answer started without one, the model cannot open another. A model that writes several thinking messages in one answer has one budget for all of them, and begins no other once the engine ended one.

## Reasoning apart from the answer

A model's reasoning comes back apart from its answer, whatever family the model is of. `anet` reads from the model's own chat template how it marks its thinking: in `<think>` blocks, in channel messages, whose `analysis` channel is reasoning and whose `final` channel is the answer, or between marks of its own, as Gemma 4, MiniMax M3, Kimi K3, K2 Horizon, Ministral 3 Reasoning and Seed-OSS do. No marker reaches either part. Where a template marks thinking in a way `anet` cannot read, the thinking stays in the answer's text, and the log says so when the model loads.

| API | Reasoning | Answer |
|---|---|---|
| OpenAI Chat Completions | `message.reasoning_content`, streamed as `delta.reasoning_content` | `message.content`, streamed as `delta.content` |
| Anthropic Messages | a `thinking` block before the text, streamed as `thinking_delta`, without a `signature` | the `text` block |

An answer that must fit a form, such as a JSON schema, is thought about first like any other, and the form holds from the end of the thinking. That takes longer and uses up part of `max_tokens`, but the values are far more often right. A request that needs no thinking switches it off with `reasoning_effort: "none"` or a budget of 0, and its answer begins with the form.

An earlier answer's reasoning sent back in a request's history (`reasoning_content`, or a `thinking` block) reaches the model's chat template, and an earlier answer whose content still holds the markup is split the same way, while markup the engine cannot read is refused with 400. `usage.completion_tokens_details.reasoning_tokens` counts every reasoning token, its markers included. A model whose chat template reads an effort is given the request's own word. Where the template refuses that word it gets the next higher one it takes, or the next lower one where there is none, and where it does not know `xhigh` or `max` it gets the nearest one it knows from `high` up. `none` is given to a template that knows it; otherwise the template is told no effort where its prompt already has the model answer at once, and what `minimal` gives where it does not.

## Operator tools

| Crate | What it does |
|---|---|
| `anet-sign` | Signs model bundles on the release build machine |
| `anet-sbom` | Writes and verifies the signed CycloneDX bill of materials of a release |
| `anet-audit` | Creates, exports and verifies the security log |
| `anet-access` | Administers the access store while the service is stopped: passwords, programs that sign in with a key or from another machine, pinned executables and site policies |

## Development crates

| Crate | What it does |
|---|---|
| `anet-test-support` | Shared test fixtures |
| `anet-coverage` | Runs model files through the runtimes and records whether their guarantees hold |
| `anet-families` | Writes a small model of each architecture and checks that the engine computes it the same however it reads |
| `anet-convert` | Quantizes, tokenizes and evaluates GGUF files on the engine's language-model runtime for the [conversion tools](conversion-tools.md) |

Every answer that carries text a model wrote, on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/v1/audio/translations` and a decision's explanation, has the header `anet-content-origin: ai-generated`, as Article 50(2) of the EU AI Act asks. Whoever shows such text to people should tell them it was written by a model where that is not obvious, and disclose it where the text is published to inform the public.
