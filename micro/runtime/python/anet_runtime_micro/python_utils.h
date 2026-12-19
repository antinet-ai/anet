#ifndef ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_PYTHON_UTILS_H_
#define ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_PYTHON_UTILS_H_

#include <Python.h>

namespace anet_runtime {

struct PyDecrefDeleter {
  void operator()(PyObject* p) const { Py_DECREF(p); }
};

int ConvertFromPyString(PyObject* obj, char** data, Py_ssize_t* length);
PyObject* ConvertToPyString(const char* data, size_t length);

}  // namespace anet_runtime

#endif
