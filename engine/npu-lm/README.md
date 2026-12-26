# npu-lm: the runtime for the AMD NPU

It runs language and vision-language models on the AMD Ryzen AI NPU. `anet` starts it as the `anet-npu-lm-worker` worker and passes it only verified model files.

Build it with `scripts/build-npu-lm` and the worker with `scripts/build-npu-lm-worker`.
