<h2 align="center">New features</h2>

- `anet` opens a full terminal screen: your machine, your models, downloads and chat in one place
- the models of December: Qwen4, Muse Glimmer 1.5, DeepSeek V4.1, GLM-5.4, Kimi K3, Inkling 2, Nemotron 3.5 and [more](https://antinet.co/docs/models)
- connect a folder of PDFs, and answers name the pages they come from
- `anet load qwen3:4b` loads a model without opening a chat

<h2 align="center">Search in your folders</h2>

- Chinese, Japanese and Korean words are found inside a sentence
- a word is found in its other forms: "dog" finds "Dogs", "city" finds "cities", "kitap" finds "kitabı"
- in 14 languages: English, Turkish, German, French, Spanish, Italian, Portuguese, Dutch, Swedish, Danish, Norwegian, Finnish, Romanian and Hungarian
- typed without accents works too: "kopek" finds "köpek"
- faster than before, with no index to build and no second model

search accuracy, top 6 results, 9,202 public questions:

| language | accuracy |
|---|---|
| English | 98.9% |
| Chinese | 98.9% |
| Turkish | 98.2% |
| German | 97.8% |
| Japanese | 96.4% |

search speed, Apple M4:

| files | duration |
|---|---|
| 1,000 | 0.12–0.14 s |
| 5,000 | 0.6–0.8 s |
| 10,000 | 1.3–1.7 s |

<h2 align="center">Improved</h2>

- every model runs with the values its maker advises, and `anet show` lists them
- answers in the chat are formatted, tables and code included
- a connected code folder is searched by its `.gitignore`, so build output stays out
- a model anet cannot load is refused before its download, with the reason
- two anet commands can start at the same moment
- picture and sound models are checked before they load, so a damaged file cannot stop the service
- apps can send `presence_penalty`, `frequency_penalty`, `repeat_penalty` and `min_p`

<h2 align="center">Fixed</h2>

- PLaMo 2 answers correctly when two requests run at once

<h2 align="center">Changed</h2>

- answers can differ from release 4, because each model now runs with its maker's values
- to keep the old values for a model, [set them for your site](https://antinet.co/docs/settings)
- with tools, a model thinks first only where its maker intends it; to ask for it, send `reasoning_effort`

<h2 align="center">Install</h2>

```bash
curl -fsSL https://antinet.co/install.sh | bash
```

if you had an older version:

```bash
anet stop
curl -fsSL https://antinet.co/install.sh | bash
```
