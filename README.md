# Antinet

Antinet is a self-improving decision layer that runs entirely on a factory's own computers.

## Layout

- `engine/`: the anet engine, a Rust workspace
  - `crates/anet-explain`: local text generation for operator explanations
  - `crates/anet-grammar` and `crates/anet-grammar-macro`: GBNF grammar construction

## Build

```bash
cd engine
cargo build
```

## Commit messages

Every commit starts with one of four tags, followed by two or three words:

- `add:` new code
- `enhance:` better existing code
- `fix:` a corrected bug
- `remove:` deleted code

Example: `remove: model downloads`
