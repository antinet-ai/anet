# engine/npu-lm

The specialist runtime for the AMD Ryzen AI NPU. It runs language and vision-language models on the NPU. `anet` starts it as the `anet-npu-lm-worker` worker and passes it only verified model files.

Build it with `scripts/build-npu-lm` and the worker with `scripts/build-npu-lm-worker` (specs/0084, 0107).
