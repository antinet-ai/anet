# Conversion tools

Build-machine tools in [`tools/`](../tools/). They run where models are prepared, never at a site.

| Tool | What it does |
|---|---|
| `tools/anet-convert-gguf` | Hugging Face checkpoint to GGUF with the converter of the engine's language-model runtime, with tokenizer and logit parity checks, provenance and signing |
| `tools/anet-convert-decide` | Hugging Face classifiers and encoders to IR or ONNX at f32, with parity checks against PyTorch, provenance and signing |
| `tools/anet-convert-trees` | XGBoost (JSON, UBJSON) and LightGBM (text) models to the engine's `.trees` file, with a parity check against the source framework and provenance; pickles are refused |
| `tools/anet-sensor-export` | Exports the TSPulse scorer to OpenVINO IR |

`anet-convert-gguf` quantizes, tokenizes and evaluates through the engine crate `anet-convert`, so the numbers it checks come from the same language-model runtime the engine runs.
