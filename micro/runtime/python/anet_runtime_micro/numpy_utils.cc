// Disallow Numpy 1.7 deprecated symbols.
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
// Since we are calling `import_array()` here, define PY_ARRAY_UNIQUE_SYMBOL
// here and NO_IMPORT_ARRAY everywhere else arrayobject.h is included
// See https://numpy.org/doc/1.16/reference/c-api.array.html#importing-the-api
#define PY_ARRAY_UNIQUE_SYMBOL anet_runtime_micro_python_interpreter_array_api
#include "python/anet_runtime_micro/numpy_utils.h"

#include <numpy/arrayobject.h>

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {

void* ImportNumpy() {
  // import_array() is actually a macro that returns NULL (in Python3), hence
  // this wrapper function with a return type of void*.
  import_array();
  return nullptr;
}

int AnetRuntimeTypeToPyArrayType(AnetRuntimeType anet_runtime_type) {
  switch (anet_runtime_type) {
    case kAnetRuntimeFloat32:
      return NPY_FLOAT32;
    case kAnetRuntimeFloat16:
      return NPY_FLOAT16;
    case kAnetRuntimeBFloat16:
      // TODO(b/329491949): Supports other ml_dtypes user-defined types.
      return NPY_USERDEF;
    case kAnetRuntimeFloat64:
      return NPY_FLOAT64;
    case kAnetRuntimeFloat8E4M3FN:
      return NPY_NOTYPE;
    case kAnetRuntimeFloat8E5M2:
      return NPY_NOTYPE;
    case kAnetRuntimeInt32:
      return NPY_INT32;
    case kAnetRuntimeUInt32:
      return NPY_UINT32;
    case kAnetRuntimeUInt16:
      return NPY_UINT16;
    case kAnetRuntimeInt16:
      return NPY_INT16;
    case kAnetRuntimeUInt8:
      return NPY_UINT8;
    case kAnetRuntimeUInt4:
      // TODO(b/246806634): NPY_UINT4 currently doesn't exist
      return NPY_BYTE;
    case kAnetRuntimeInt4:
      // TODO(b/246806634): NPY_INT4 currently doesn't exist
      return NPY_BYTE;
    case kAnetRuntimeInt2:
      // TODO(b/246806634): NPY_INT2 currently doesn't exist
      return NPY_BYTE;
    case kAnetRuntimeInt8:
      return NPY_INT8;
    case kAnetRuntimeInt64:
      return NPY_INT64;
    case kAnetRuntimeUInt64:
      return NPY_UINT64;
    case kAnetRuntimeString:
      return NPY_STRING;
    case kAnetRuntimeBool:
      return NPY_BOOL;
    case kAnetRuntimeComplex64:
      return NPY_COMPLEX64;
    case kAnetRuntimeComplex128:
      return NPY_COMPLEX128;
    case kAnetRuntimeResource:
    case kAnetRuntimeVariant:
      return NPY_OBJECT;
    case kAnetRuntimeNoType:
      return NPY_NOTYPE;
      // Avoid default so compiler errors created when new types are made.
  }
  return NPY_NOTYPE;
}

AnetRuntimeType AnetRuntimeTypeFromPyType(int py_type) {
  switch (py_type) {
    case NPY_FLOAT32:
      return kAnetRuntimeFloat32;
    case NPY_FLOAT16:
      return kAnetRuntimeFloat16;
    case NPY_FLOAT64:
      return kAnetRuntimeFloat64;
    case NPY_INT32:
      return kAnetRuntimeInt32;
    case NPY_UINT32:
      return kAnetRuntimeUInt32;
    case NPY_INT16:
      return kAnetRuntimeInt16;
    case NPY_UINT8:
      return kAnetRuntimeUInt8;
    case NPY_INT8:
      return kAnetRuntimeInt8;
    case NPY_INT64:
      return kAnetRuntimeInt64;
    case NPY_UINT64:
      return kAnetRuntimeUInt64;
    case NPY_BOOL:
      return kAnetRuntimeBool;
    case NPY_OBJECT:
    case NPY_STRING:
    case NPY_UNICODE:
      return kAnetRuntimeString;
    case NPY_COMPLEX64:
      return kAnetRuntimeComplex64;
    case NPY_COMPLEX128:
      return kAnetRuntimeComplex128;
    case NPY_USERDEF:
      // User-defined types are defined in ml_dtypes. (bfloat16, float8, etc.)
      // Fow now, we only support bfloat16.
      return kAnetRuntimeBFloat16;
      // Avoid default so compiler errors created when new types are made.
  }
  return kAnetRuntimeNoType;
}

AnetRuntimeType AnetRuntimeTypeFromPyArray(const PyArrayObject* array) {
  int pyarray_type = PyArray_TYPE(array);
  return AnetRuntimeTypeFromPyType(pyarray_type);
}

}  // namespace anet_runtime
