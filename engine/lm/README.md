# lm: the runtime for Intel hardware

It runs language and vision-language models on the Intel CPU, the iGPU / Arc and the Core Ultra NPU, and also carries speech and image generation code. `anet` starts it as the `anet-lm-worker` worker and passes it only verified model files.

Build it with `scripts/build-lm` and the worker with `scripts/build-lm-worker`.
