# 0062 Grammar-constrained answers at the speed of plain answers, and a speed benchmark

| Field | Value |
|---|---|
| Status | Superseded by specs/0063 before review |
| Implements | The first item of the inference review of 2026-11-16 (TODO.md, "Inference speed before release"): the largest loss measured on our own path, and the measurement every later speed spec needs |
| Affects | `anet-explain` (`chat.rs`: the sampling step of the generation loop; `sampler_config.rs`: the grammar split out of the chain; `errors.rs`); `anet-serve` (`api/bounds.rs`: thinking under a grammar; tests); `anet-coverage` (a `speed` mode); `TODO.md` |
| Approved by | |

## Problem and outcome

A vendor asks Antinet for an answer it can parse: a JSON schema, a tool call, a typed answer or an operator explanation. Each of these is constrained by a grammar. Measured on 2026-11-16, a grammar-constrained answer comes out about three times slower than the same model's plain answer, so an application waits about three times as long for exactly the answers it acts on. On the 4-core floor machine the loss grows with the model's vocabulary.

A second defect showed in the same run: a thinking model (Qwen3) asked for a JSON object answered `{}`, because the grammar forbade the thinking block the model wanted to open.

Antinet also has no repeatable way to measure its own speed. The coverage records of specs/0021 time a 13 to 48 token answer and vary too much to compare. Every later speed change (the prompt cache, the llama.cpp upgrade, speculative decoding) needs a number from our own path that can be rerun on the x86 floor machine.

Outcome:
- On the test model, a JSON-constrained answer decodes at no less than 90% of the plain answer's speed (today 34%).
- At temperature 0 every grammar-constrained answer is the same, token for token, as today.
- A thinking model asked for JSON gets JSON with content, or a clear refusal, never `{}` by accident.
- `anet-coverage speed` prints and records prompt and decode speed through the engine's own load path, on any machine.

## Intent

The worker checks the grammar against the one token it is about to keep, and walks the whole vocabulary only when that token is refused, as llama.cpp's own server does. A benchmark mode measures the engine's own path.

## Context

- **Measured on 2026-11-16, Apple M4, CPU only, 4 threads, Qwen3 0.6B Q4_K_M (vocabulary 151,936), our llama.cpp pin 5f55650.** The harness loaded the model through the signed import path (`get_model`, `ChatBuilder`, `complete`) with a 4,096-token context, a 515 to 536 token prompt, greedy sampling and a 128-token cap, two runs each:

  | Run | Prefill | Decode |
  |---|---|---|
  | anet, repack off (the floor default) | 139 to 142 t/s | 38 to 39 t/s |
  | anet, repack on | 235 to 247 t/s | 40 to 43 t/s |
  | anet, repack on, JSON grammar | 231 to 260 t/s | 14.1 to 14.3 t/s |
  | llama-bench at the pin, flash attention on, 600-token prompt / 128 tokens at depth 512 | 244 t/s | 42.6 t/s |

  The grammar costs about 46 ms per token (1/14.2 − 1/41.5 s). Without it, our decode is within 10% of raw llama.cpp at the same depth, so the wrapper itself loses little.
- **Measured, same run:** with the JSON grammar and the template's default thinking, Qwen3 answered the single token `{}\n` and stopped. With `enable_thinking` false it wrote the requested object.
- **Read from our code, 2026-11-16:**
  - `sample_and_decode_next_token` (`chat.rs`) calls `LlamaSampler::sample`, which runs the whole chain over all logits and accepts the token.
  - The chat, Messages and Responses routes put the grammar first in the chain (`build_sampler`, `api/bounds.rs`), so it runs over the whole vocabulary on every token. The coverage tool does the same.
  - The explainer (`anet-pipeline/src/explainer.rs`) and the decision route (`anet-serve/src/decisions.rs`) use `SamplerPresets::grammar`: top-k 20, top-p 0.95, temperature, then the grammar, then greedy. When none of the 20 candidates fits the grammar, every candidate is −∞, greedy picks one anyway, and accepting it throws "Unexpected empty grammar stack" inside llama.cpp (`llama-grammar.cpp`), a C++ exception crossing an `extern "C"` call. The explanation grammar's length limit makes this reachable: at the limit only `.`, `!` or `?` may follow. Read from source, not reproduced.
  - The chat routes set no template variable when a grammar applies; `decisions.rs` and the explainer set `enable_thinking` false.
- **Read from llama.cpp's server** (`common/sampling.cpp`, `common_sampler_sample`, at our pin and at head): it samples with the chain minus the grammar, checks the chosen token by applying the grammar to a one-token array, and only when that token is refused resets the candidates from the logits, applies the grammar, then the chain, and samples again. The binding already exposes what this needs: `LlamaContext::token_data_array`, `LlamaTokenDataArray::apply_sampler` and `selected_token`, `LlamaSampler::apply` and `accept`.
- **Reasoned:** for greedy decoding the result is the same as masking first, since the most likely token is kept only when the grammar accepts it. For sampling, drawing from the model's distribution and redrawing from the grammar's distribution on refusal yields the grammar-constrained distribution exactly: for a valid token t with model probability p, the chance of keeping it is p + (1 − Z)·p/Z = p/Z, where Z is the probability mass the grammar accepts, provided the truncating steps (top-k, top-p) are not involved. With them, the first draw truncates the model's own distribution, not the grammar's. llama.cpp's server accepts this difference.

## Scope

In:
- Check-first grammar sampling in the worker, for every sampler with a grammar.
- A typed error in place of the C++ exception when the grammar accepts no token.
- Thinking under a grammar on the chat, Messages and Responses routes.
- `anet-coverage speed`.

Out, each its own spec in the order of TODO.md "Inference speed before release":
- Replacing GBNF with llguidance, and the silent fallbacks of `anet-grammar/src/json.rs`.
- The prompt cache with several entries, batched embeddings, the llama.cpp upgrade, the repack default, speculative decoding, several sequences per model, per-instruction-set builds.

## Requirements

| ID | Requirement |
|---|---|
| GSP-1 | WHEN a sampler configuration includes a grammar, the worker SHALL select a token with the configuration's other steps over the full logits, keep it if the grammar accepts it, and otherwise apply the grammar to the full logits followed by the other steps and select again. |
| GSP-2 | The worker SHALL advance the grammar and the other steps exactly once per kept token, and SHALL keep only tokens the grammar accepts. |
| GSP-3 | WHILE the final step is greedy, a grammar-constrained answer SHALL equal, token for token, the answer of the same request with the grammar applied before every step. |
| GSP-4 | IF the grammar accepts no token of the vocabulary, THEN the worker SHALL end the answer with a typed error that names the grammar as the cause, and SHALL NOT pass any token to the grammar. |
| GSP-5 | WHEN a request to the chat, Messages or Responses route applies a grammar (`response_format` of type `json_object` or `json_schema`, or tools) and does not set `enable_thinking` in `chat_template_kwargs`, the service SHALL render the template with `enable_thinking` false. |
| GSP-6 | IF such a request sets `enable_thinking` true, THEN the service SHALL refuse it as an invalid request naming `chat_template_kwargs.enable_thinking` and the field that applies the grammar. |
| GSP-7 | WHEN `anet-coverage speed <gguf>... --out <dir> [--threads <n>] [--no-repack]` runs, it SHALL sign, import, verify and load each model as a site does and record per model: the prompt length and prefill tokens per second; decode tokens per second over 128 tokens after that prompt, plain and under the JSON grammar; the threads, the repack setting, the CPU's repack set, operating system, architecture and engine commit. It SHALL write no prompt or answer text. |
| GSP-8 | On the test model on the development Mac, the decode speed under the JSON grammar recorded by GSP-7 SHALL be at least 90% of the plain decode speed. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| GSP-1, GSP-2 | Unit tests in `anet-explain` on the test model: a JSON-grammar answer parses; a counting sampler wrapped around the grammar sees one accept per kept token; a forced refusal (a grammar that rejects the model's first choice) takes the second path. | Owed |
| GSP-3 | Test model, temperature 0: the JSON-grammar answer and the explanation-grammar answer equal those of the grammar-first chain, built in the test, for three prompts. | Owed |
| GSP-4 | Unit test: a grammar that accepts nothing after its first token ends the answer with the typed error and the process stays up. The explanation grammar at its length limit no longer reaches the throw. | Owed |
| GSP-5, GSP-6 | `anet-serve` tests on the test model: a `json_object` request without `chat_template_kwargs` answers a non-empty object; the same request with `enable_thinking` true is refused with code `invalid_request`. | Owed |
| GSP-7 | Run `anet-coverage speed` on the test model; the record has every field and the output directory holds no prompt or answer text (the COV-10 check of specs/0021). | Owed |
| GSP-8 | The GSP-7 record on the development Mac. The same run on the x86 floor machine goes to TODO.md "Not yet verified". | Owed |

## Design

- **The sampler:** `SamplerConfig::to_stateful` returns the grammar and the rest of the chain as two samplers. Each token, the worker:
  1. reads the logits into a token array;
  2. applies the chain and reads the selected token;
  3. applies the grammar to a one-token array holding that token;
  4. if its logit stays finite, accepts the token in the grammar and in the chain;
  5. otherwise refills the array from the logits, applies the grammar, refuses with GSP-4 if every logit is −∞, applies the chain, accepts the new token in both.

  A configuration without a grammar keeps today's single `sample` call.
- **Why the order of steps changes nothing for the explainer:** the explainer's chain ends in greedy, so it gets the GSP-3 guarantee. Its top-k 20 no longer runs before the grammar on the refusal path, which removes the empty-candidate throw.
- **Thinking:** GSP-5 matches what `decisions.rs` and the explainer already do. Refusing thinking plus a grammar (GSP-6) is the strict choice; a later spec can start the grammar after the thinking block ends with llama.cpp's lazy grammar triggers.
- **The benchmark** lives in `anet-coverage`, which already signs, imports and loads models through the site's path, so it measures what a site runs. Its prompt is fixed filler text from the tool itself.
- **Alternatives:**
  - *llguidance now.* Its masks take about 50 µs on a 128k vocabulary on an EPYC core (its own figures), so it would close the gap as well. Not chosen for this spec: it adds a dependency tree to review, replaces `anet-grammar`'s JSON converter and needs the tool-call grammars ported. It is the next grammar spec, and check-first stays useful with it, since checking one token is cheaper than any mask.
  - *Top-k before the grammar everywhere.* Faster, but it is the explainer's crash.
  - *Check-first for greedy only.* Exact for sampling too, but sampled grammar answers would stay three times slower. The reviewer may choose this.
- **Reversible:** the sampling step is local to the worker, and the old chain can be built from the same configuration.

## Risks and open questions

- **For the reviewer:** at temperatures above 0 with top-k or top-p, the first draw truncates the model's own distribution, not the grammar's (Context). Accept, as llama.cpp does, or keep the full mask for sampled answers?
- **For the reviewer:** GSP-6 refuses thinking with a grammar instead of supporting it. Accept for now?
- A token the model strongly prefers but the grammar refuses costs one extra full pass, so an answer the model fights all the way takes about as long as today, never longer by more than one cheap check per token.
- The x86 number is owed until the floor machine is at hand.

## Status log

- 2026-11-16: Draft, from the inference review of 2026-11-16 and the measurements in Context.
- 2026-11-16: Superseded by specs/0063 before review. Its measurements are in 0063's Context. Its sampling requirements (GSP-1 to GSP-4) are 0063's GRD-1 to GRD-4, its benchmark (GSP-7, GSP-8) is BEN-1 to BEN-4 and GRD-10, and its refusal of thinking under a grammar (GSP-5, GSP-6) is replaced by 0063's GRD-5 and GRD-6, which start the grammar after the thinking block.
