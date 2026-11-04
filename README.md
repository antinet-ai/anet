# Antinet

Antinet is a self-improving decision layer that runs entirely on a factory's own computers.

## Layout

- `engine/`: the anet engine, a Rust workspace
  - `crates/anet-explain`: local text generation for operator explanations
  - `crates/anet-grammar` and `crates/anet-grammar-macro`: GBNF grammar construction
  - `crates/anet-trust`: signed model bundles, verified on import and on every load, kept in a private store; the security log; caller authentication and access rules
  - `crates/anet-access`: administration of the access store (the first SecurityAdmin, principals, roles, passwords, program keys, site policies)
  - `crates/anet-test-support`: fixtures the test suites share
  - `crates/anet-sign`: signing tool for model bundles, run on the release build machine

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
