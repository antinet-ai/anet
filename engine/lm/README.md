# engine/lm

The specialist runtime for Intel hardware: the CPU, the iGPU / Arc and the Core Ultra NPU. It runs language and vision-language models, and also carries speech and image generation code. `anet` starts it as the `anet-lm-worker` worker and passes it only verified model files.

Build it with `scripts/build-lm` and the worker with `scripts/build-lm-worker` (specs/0083, 0100, 0108).
