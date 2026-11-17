# Contributing

Open an issue to describe a bug or a change before sending a large pull request, so the approach can be agreed first. A pull request should build with `cargo build` in `engine/`, pass `cargo test` and `cargo clippy --all-targets -- -D warnings` for the crates it touches, and keep `cargo fmt` clean.

Security bugs are not reported in issues or pull requests; follow [SECURITY.md](../SECURITY.md) instead.

## Commit messages

Every commit starts with one of four tags followed by two or three words that name the change:

- `add:` for new code
- `enhance:` for better existing code
- `fix:` for a corrected bug
- `remove:` for deleted code

An example is `remove: model downloads`.
