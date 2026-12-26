# rack-llm: the runtime for NVIDIA GPU racks

It serves one language or vision-language model to many users at once on NVIDIA workstation and data-center GPUs. It batches concurrent requests continuously and spreads a model across several GPUs. It is the Python package `anet_rack_llm`, with its CUDA and C++ kernels in `csrc/`, and it accepts a model only from the file descriptors `anet` passes after verifying it.

Build the wheel with `scripts/build-rack-llm`.
