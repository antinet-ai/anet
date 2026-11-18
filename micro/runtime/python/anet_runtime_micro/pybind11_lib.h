#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifndef ANET_RUNTIME_MICRO_PYTHON_INTERPRETER_SRC_PYBIND11_LIB_H_
#define ANET_RUNTIME_MICRO_PYTHON_INTERPRETER_SRC_PYBIND11_LIB_H_

namespace py = pybind11;

namespace anet_runtime {

// Convert PyObject* to py::object with no error handling.

inline py::object Pyo(PyObject* ptr) {
  return py::reinterpret_steal<py::object>(ptr);
}

// Raise an exception if the PyErrOccurred flag is set or else return the Python
// object.

inline py::object PyoOrThrow(PyObject* ptr) {
  if (PyErr_Occurred() || ptr == nullptr) {
    throw py::error_already_set();
  }
  return Pyo(ptr);
}

[[noreturn]] inline void ThrowTypeError(const char* error_message) {
  PyErr_SetString(PyExc_TypeError, error_message);
  throw pybind11::error_already_set();
}

[[noreturn]] inline void ThrowValueError(const char* error_message) {
  PyErr_SetString(PyExc_ValueError, error_message);
  throw pybind11::error_already_set();
}

[[noreturn]] inline void ThrowIndexError(const char* error_message) {
  PyErr_SetString(PyExc_IndexError, error_message);
  throw pybind11::error_already_set();
}

[[noreturn]] inline void ThrowRuntimeError(const char* error_message) {
  PyErr_SetString(PyExc_RuntimeError, error_message);
  throw pybind11::error_already_set();
}

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_PYTHON_INTERPRETER_SRC_PYBIND11_LIB_H_