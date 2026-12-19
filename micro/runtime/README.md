# Antinet micro runtime (ANET_MICRO_RUNTIME)

The Antinet micro runtime runs models on bare-metal systems, DSPs and microcontrollers with limited memory (tens to hundreds of kilobytes). It reads models in the `.tflite` FlatBuffers format and is the runtime that `micro/` builds its firmware and host tests on.

CMake is the build: `micro/CMakeLists.txt` builds the runtime for the host and for each target in `micro/targets/`, with the optimized kernels for Arm Cortex-M (CMSIS-NN) and the Espressif ESP32-S3 (ESP-NN).

## Documentation

* **Core Concepts:**
  * [Memory Management](docs/memory_management.md)
  * [Error Handling & Defensive Programming](docs/error_handling_guide.md)
  * [Logging](docs/logging.md)
* **Porting & Hardware Optimization:**
  * [Optimized Kernel Implementations](docs/optimized_kernel_implementations.md)
  * [New Platform Support](docs/new_platform_support.md)
  * [Arm IP Support](docs/arm.md)
  * [Software Emulation (QEMU)](docs/qemu.md)
* **Tooling, Compression & Python:**
  * [Model Compression Guide](docs/compression.md) & [Tutorial](anet_runtime/micro/compression/tutorial/mnist_compression_tutorial.md)
  * [Python Interpreter & Dev Guide](python/anet_runtime_micro/README.md)
  * [Layer-by-Layer Debugging Tool](docs/debugging_output.md)
  * [Benchmarks](anet_runtime/micro/benchmarks/README.md) and [Profiling](docs/profiling.md)

Security reports follow the repository's [security policy](../../SECURITY.md).
