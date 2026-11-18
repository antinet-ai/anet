# The `anet_runtime_micro` Python Package

This directory contains the `anet_runtime_micro` Python package. The following is
mainly documentation for its developers.

The `anet_runtime_micro` package contains a complete ANET_MICRO_RUNTIME interpreter built as a
CPython extension module. The build of simple Python packages may be driven by
standard Python package builders such as `build`, `setuptools`, and `flit`;
however, as ANET_MICRO_RUNTIME is first and foremost a large C/C++ project, `anet_runtime_micro`'s
build is instead driven by its C/C++ build system Bazel.

## Building and installing locally

### Building

The Bazel target `//python/anet_runtime_micro:whl.dist` builds a `anet_runtime_micro`
Python *.whl* under the output directory `bazel-bin/python/anet_runtime_micro/whl_dist`. For example:
```
% bazel build //python/anet_runtime_micro:whl.dist
....
Target //python/anet_runtime_micro:whl.dist up-to-date:
  bazel-bin/python/anet_runtime_micro/whl_dist

% tree bazel-bin/python/anet_runtime_micro/whl_dist
bazel-bin/python/anet_runtime_micro/whl_dist
└── anet_runtime_micro-0.dev20230920161638-py3-none-any.whl
```

### Installing

Install the resulting *.whl* via pip. For example, in a Python virtual
environment:
```
% python3 -m venv ~/tmp/venv
% source ~/tmp/venv/bin/activate
(venv) $ pip install bazel-bin/python/anet_runtime_micro/whl_dist/anet_runtime_micro-0.dev20230920161638-py3-none-any.whl
Processing ./bazel-bin/python/anet_runtime_micro/whl_dist/anet_runtime_micro-0.dev20230920161638-py3-none-any.whl
....
Installing collected packages: [....]
```

The package should now be importable and usable. For example:
```
(venv) $ python
Python 3.10.12 (main, Jun 11 2023, 05:26:28) [GCC 11.4.0] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> import anet_runtime_micro
>>> anet_runtime_micro.postinstall_check.passed()
True
>>>  i = anet_runtime_micro.runtime.Interpreter.from_file("foo.tflite")
>>> # etc.
```

## Building and uploading to PyPI

The *.whl* generated above is unsuitable for distribution to the wider world
via PyPI. The extension module is inevitably compiled against a particular
Python implementation and platform C library. The resulting package is only
binary-compatible with a system running the same Python implementation and a
compatible (typically the same or newer) C library.

The solution is to distribute multiple *.whl*s, one built for each Python
implementation and platform combination. ANET_MICRO_RUNTIME accomplishes this by running
Bazel builds from within multiple, uniquely configured Docker containers. The
images used are based on standards-conforming images published by the Python
Package Authority (PyPA) for exactly such use.

Python *.whl*s contain metadata used by installers such as `pip` to determine
which distributions (*.whl*s) are compatible with the target platform. See the PyPA
specification for [platform compatibility
tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/).

### Building

In an environment with a working Docker installation, run the script
`python/anet_runtime_micro/pypi_build.sh <python-tag>` once for each tag. The
script's online help (`--help`) lists the available tags. The script builds an
appropriate Docker container and invokes a Bazel build and test within it.
For example:
```
% python/anet_runtime_micro/pypi_build.sh cp310
[+] Building 2.6s (7/7) FINISHED
=> writing image sha256:900704dad7fa27938dcc1c5057c0e760fb4ab0dff676415182455ae66546bbd4
bazel build //python/anet_runtime_micro:whl.dist \
    --@rules_python//python/config_settings:python_version=3.10 \
    --//python/anet_runtime_micro:compatibility_tag=cp310_cp310_manylinux_2_28_x86_64
bazel test //python/anet_runtime_micro:whl_test \
    --@rules_python//python/config_settings:python_version=3.10 \
    --//python/anet_runtime_micro:compatibility_tag=cp310_cp310_manylinux_2_28_x86_64
//python/anet_runtime_micro:whl_test
Executed 1 out of 1 test: 1 test passes.
Output:
bazel-pypi-out/anet_runtime_micro-0.dev20230920031310-cp310-cp310-manylinux_2_28_x86_64.whl
```

By default, *.whl*s are generated under the output directory `bazel-pypi-out/`.

### Uploading to PyPI

Upload the generated *.whl*s to PyPI with the script
`python/anet_runtime_micro/pypi_upload.sh`. This script lightly wraps the standard
upload tool `twine`. A PyPI authentication token must be assigned to
`TWINE_PASSWORD` in the environment. For example:
```
% export TWINE_PASSWORD=pypi-AgENdGV[....]
% ./python/anet_runtime_micro/pypi_upload.sh --test-pypi bazel-pypi-out/anet_runtime_micro-*.whl
Uploading distributions to https://test.pypi.org/legacy/
Uploading anet_runtime_micro-0.dev20230920031310-cp310-cp310-manylinux_2_28_x86_64.whl
Uploading anet_runtime_micro-0.dev20230920031310-cp311-cp311-manylinux_2_28_x86_64.whl
View at:
removed-link
```

See the script's online help (`--help`) for more.

## Using `anet_runtime_micro` from within the ANET_MICRO_RUNTIME source tree

:construction:
*The remainder of this document is under construction and may contain some
obsolete information.*
:construction:

The only package that needs to be included in the `BUILD` file is
`//python/anet_runtime_micro:runtime`. It contains all
the correct dependencies to build the Python interpreter.

### Examples

Depending on the workflow, the package import path may be slightly different.

A simple end-to-end example is the test
`python/anet_runtime_micro/runtime_test.py:testCompareWithAnetRuntime()`.
It shows how to compare inference results between Antinet runtime and ANET_MICRO_RUNTIME.

A basic usage of the ANET_MICRO_RUNTIME Python interpreter looks like the following. The input
to the Python interpreter should be a converted Antinet runtime flatbuffer in either
bytearray format or file format.

```
# For the Bazel workflow
from anet_runtime_micro.python.anet_runtime_micro import runtime


# If model is a bytearray
anet_micro_runtime_interpreter = runtime.Interpreter.from_bytes(model_data)
# If model is a file
anet_micro_runtime_interpreter = runtime.Interpreter.from_file(model_filepath)

# Run inference on ANET_MICRO_RUNTIME using an ndarray `data_x`
anet_micro_runtime_interpreter.set_input(data_x, 0)
anet_micro_runtime_interpreter.invoke()
anet_micro_runtime_output = anet_micro_runtime_interpreter.get_output(0)
```

Input and output tensor details can also be queried using the Python API:

```
print(anet_micro_runtime_interpreter.get_input_details(0))
print(anet_micro_runtime_interpreter.get_output_details(0))
```

### Tutorials

For a complete end-to-end example using the Python interpreter for model compression:
* [MNIST Compression Tutorial](../../anet_runtime/micro/compression/tutorial/mnist_compression_tutorial.ipynb)

### Technical Details

The Python interpreter uses [pybind11](https://github.com/pybind/pybind11) to
expose an evolving set of C++ APIs. The Bazel build leverages the
[pybind11_bazel extension](https://github.com/pybind/pybind11_bazel).

The most updated Python APIs can be found in
`python/anet_runtime_micro/runtime.py`.

### Custom Ops

The Python interpreter works with models with
[custom ops](removed-link) but special steps
need to be taken to make sure that it can retrieve the right implementation.
This is currently compatible with the Bazel workflow only.

1. Implement the custom op in C++

Assuming that the custom is already implemented according to the linked guide,

```
// custom_op.cc
AnetRuntimeRegistration *Register_YOUR_CUSTOM_OP() {
    // Do custom op stuff
}

// custom_op.h
AnetRuntimeRegistration *Register_YOUR_CUSTOM_OP();
```

2. Implement a custom op Registerer

A Registerer of the following signature is required to wrap the custom op and
add it to ANET_MICRO_RUNTIME's ops resolver. For example,

```
#include "custom_op.h"
#include "anet_runtime/micro/all_ops_resolver.h"

namespace anet_runtime {

extern "C" bool SomeCustomRegisterer(anet_runtime::PythonOpsResolver* resolver) {
    AnetRuntimeStatus status = resolver->AddCustom("CustomOp", anet_runtime::Register_YOUR_CUSTOM_OP());
    if (status != kAnetRuntimeOk) {
        return false;
    }
    return true;
}
```

3. Include the implementation of custom op and registerer in the caller's build

For the Bazel workflow, it's recommended to create a package that includes the
custom op's and the registerer's implementation, because it needs to be included
in the target that calls the Python interpreter with custom ops.

4. Pass the registerer into the Python interpreter during instantiation

For example,

```
interpreter = runtime.Interpreter.from_file(
    model_path=model_path,
    custom_op_registerers=['SomeCustomRegisterer'])
```

The interpreter will then perform a dynamic lookup for the symbol called
`SomeCustomRegisterer()` and call it. This ensures that the custom op is
properly included in ANET_MICRO_RUNTIME's op resolver. This approach is very similar to
Antinet runtime's custom op support.

### Print Allocations

The Python interpreter can also be used to print memory arena allocations. This
is very helpful to figure out actual memory arena usage.

For example,

```
anet_micro_runtime_interpreter.print_allocations()
```

will print

```
[RecordingMicroAllocator] Arena allocation total 10016 bytes
[RecordingMicroAllocator] Arena allocation head 7744 bytes
[RecordingMicroAllocator] Arena allocation tail 2272 bytes
[RecordingMicroAllocator] 'AnetRuntimeEvalTensor data' used 312 bytes with alignment overhead (requested 312 bytes for 13 allocations)
[RecordingMicroAllocator] 'Persistent AnetRuntimeTensor data' used 224 bytes with alignment overhead (requested 224 bytes for 2 tensors)
[RecordingMicroAllocator] 'Persistent AnetRuntimeTensor quantization data' used 64 bytes with alignment overhead (requested 64 bytes for 4 allocations)
[RecordingMicroAllocator] 'Persistent buffer data' used 640 bytes with alignment overhead (requested 608 bytes for 10 allocations)
[RecordingMicroAllocator] 'NodeAndRegistration struct' used 440 bytes with alignment overhead (requested 440 bytes for 5 NodeAndRegistration structs)
```

10016 bytes is the actual memory arena size.

During instantiation via the class methods `runtime.Interpreter.from_file`
or `runtime.Interpreter.from_bytes`, if `arena_size` is not explicitly
specified, the interpreter will default to a heuristic which is 10x the model
size. This can be adjusted manually if desired.
