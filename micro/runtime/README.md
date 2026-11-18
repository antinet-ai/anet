# Antinet micro runtime (ANET_MICRO_RUNTIME)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Core (Linux)](removed-link)](removed-link)
[![Windows](removed-link)](removed-link)
[![Cortex-M](removed-link)](removed-link)
[![Xtensa](removed-link)](removed-link)
[![Hexagon](removed-link)](removed-link)
[![PyPI](removed-link)](removed-link)

Antinet micro runtime is designed to run deep learning models on bare-metal systems, DSPs, and microcontrollers with limited memory (tens to hundreds of kilobytes). It runs models converted via [Antinet runtime](removed-link) and [reference framework](removed-link).

---

## Supported Hardware & Ecosystems

* **Tier-1 Architectures (Tested in CI):** Arm Cortex-M (CMSIS-NN / Corstone), Cadence Xtensa (HiFi 3/4/5, Vision P6), Qualcomm Hexagon, and x86/Windows.
* **Community Platforms & SDKs:** [Arduino](removed-link), [Coral Dev Board Micro](https://github.com/google-coral/coralmicro), [Espressif ESP32](removed-link), [Renesas](removed-link), [Silicon Labs](https://github.com/SiliconLabsSoftware/machine_learning_applications/), and [Ingenic MIPS](removed-link).

---

## Documentation

* **Core Concepts:**
  * [Memory Management](docs/memory_management.md)
  * [Error Handling & Defensive Programming](docs/error_handling_guide.md)
  * [Logging](docs/logging.md)
  * [Continuous Integration](docs/continuous_integration.md)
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

---

## Community & Contributing

* **Questions & Issues:** Please file a [GitHub Issue](removed-link).
* **Contributing:** Review our [Contributing Guide](CONTRIBUTING.md).
* **Security:** Report vulnerabilities according to our [Security Policy](SECURITY.md).
