# Vision tier

[`vision/`](../vision/) holds `anet-vision`, the video and vision tier in C++: camera intake, detection, tracking and the console. It was imported by specs/0030.

- **Runs as a worker.** Since specs/0031 it runs only as a capped worker of `anet serve --vision`, reached through `/v1/vision/api/{route}`, `/v1/vision/media/{path}` and `/v1/vision/events`, with `anet-access` roles.
- **Signed models only.** Since specs/0032 it loads only vendor-signed vision bundles, imported with `anet vision import` and made active with `anet vision models activate`.
- **Development build.** It stays a development build until specs/0033 hardens it.
- **Third-party code.** `vision/scripts/fetch-third-party` fetches its pinned third-party code into `vendor/vision/`.

Build and component details are in [`vision/README.md`](../vision/README.md).
