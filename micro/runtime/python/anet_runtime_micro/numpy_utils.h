#ifndef ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_NUMPY_UTILS_H_
#define ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_NUMPY_UTILS_H_

// Disallow Numpy 1.7 deprecated symbols.
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL anet_runtime_micro_python_interpreter_array_api
#include <numpy/ndarraytypes.h>

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {

void* ImportNumpy();
int AnetRuntimeTypeToPyArrayType(AnetRuntimeType anet_runtime_type);
AnetRuntimeType AnetRuntimeTypeFromPyType(int py_type);
AnetRuntimeType AnetRuntimeTypeFromPyArray(const PyArrayObject* array);

}  // namespace anet_runtime

#endif
