# Model families

anet loads a language model from its GGUF file, and reads what the model needs from that file. These are the families it was checked with, in the sizes their makers and the best-known publishers offer. Pull one by its repository, `anet pull hf.co/<owner>/<repository>:<quantization>`, and anet says before the download whether it fits your machine.

| Family | Sizes |
|---|---|
| Qwen4 | 35B-A3B |
| Qwen3.8 | 27B, Flash Next, 2.4T-A95B |
| Muse | Glimmer 30B, Glimmer 1.5 30B, Spark Open 816B-A42B |
| Inkling 2 | Mini, Small |
| Gemma 4 | E2B, E4B, 12B, 26B-A4B, 31B |
| Nemotron 3 and 3.5 | Nano 30B-A3B, Super 120B-A12B, Ultra 550B-A55B; Lightning 30B-A3B, Bolt 74B-A9B, Bolt E4B |
| DeepSeek V4 and V4.1 | V4 Flash, V4.1 Flash |
| GLM-5 | 5, 5.1, 5.2, 5.3, 5.3 Flash, 5.4 |
| Kimi K3 | K3, K3.1 Pro |
| MiniMax M3 | M3, M3.1 Flash |
| Mistral | Large 4 1T-A52B, NemoChonk Nano 95B-A7B, NemoChonk Flash 422B-A24B, Devstral Small 2 24B, Devstral 2 123B |
| gpt-oss | 20B, 120B |
| Granite 4.2 | 3B, 8B, 30B |
| Laguna 2.1 | XS, S |
| Step | 3.7 Flash |
| Hy3 | 295B-A21B |
| Ling 3 | 3.0 Flash |

## How they were checked

- **Every size above, by its published file.** anet sets the model up from the header of the file, with every tensor at its place and in its shape, and tells the memory it takes.
- **Every architecture, by computing it.** A small model of each has to give the same scores however anet reads a text: at once, in steps, continued from a saved state, beside other requests, and after words were taken back.
- **On real weights in anet:** gpt-oss 20B and Gemma 4 E2B, and Muse Glimmer 1.5 30B with a short question, packed to three bits, beside the models of the catalog (`anet pull` without an address). The other sizes were checked in the two ways above.

The first Inkling and Inkling Small are not supported: the runtime has no code for their architecture, and anet refuses them before the download.

A model whose family is not in the table often loads as well. anet knows more than 150 architectures, and refuses a file it cannot load with the reason, before its weights are downloaded.
