# Antinet Codon Beta

| Field | Value |
|---|---|
| Name | Antinet Codon Beta |
| Version | `1.0.0-beta.1` |
| File | `antinet-codon-1.0.0-beta.1-54m-2bit.bin` |
| SHA-256 | `fbbbad2d501a141888368de6262d61dade60ea9e3104d7db43727937c3f10c6c` |
| Size | 14,488,320 bytes |
| Parameters | 54 million stored, at 2 bits (ternary and 2-bit weights, int8 key-value cache) |
| Shape | 20 layers, width 576, feed-forward 768, 8 query heads sharing 1 key-value head, 24,576-token vocabulary, 512-token context |
| Source | Distilled from SmolLM2-135M-Instruct by a third party; file `model/model-cp-chat-512.ellm` of `github.com/ViezeVingertjes/esp32s3-chat-llm` at commit `880b2d86662e251460691b8d09eea688782eec11`, fetched by `micro/scripts/fetch-third-party` and checked by SHA-256 |
| Mirror | `huggingface.co/Antinet/codon-beta`, commit `54fa3d1dfaef6b1cf2e647aed4b60f29c89f168d` (the same file, the lock's first source) |
| Runs on | The ESP32-S3 chat firmware (specs/0113): ESP32-S3 with 16 MB flash and 8 MB octal PSRAM |
| Speed on the board | About 2.3 to 2.5 tokens/s; the first reply text 3 to 5 s after a message; 20 s to verify and load at start |

## What it is for

Small talk at a machine: greetings and short questions, answered on the chip with no network.

## What it cannot do

- Its facts are unreliable: it says Berlin is Germany's capital, but it also gives wrong numbers, wrong mechanisms and replies that drift from the question. Nobody may act on what it says.
- It holds 512 tokens of conversation; older turns are dropped as a conversation grows.
- A reply stops at 256 tokens.
- It cannot be retrained or rebuilt here: the tool that writes its file format is not published.
- It fills the board's flash, so the board keeps no earlier version and runs no decision model beside it. Earlier versions come back by uploading them from `anet`'s model store.

## Accuracy

Not measured by Antinet yet. The source reports an IFEval score of 20.8, against 29.9 for the model it was distilled from. `1.0.0` waits for a model Antinet has tested against its own bar.
