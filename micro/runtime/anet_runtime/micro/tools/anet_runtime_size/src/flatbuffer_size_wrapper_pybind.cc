#include <pybind11/pybind11.h>

#include "flatbuffer_size_wrapper.h"

namespace py = pybind11;

PYBIND11_MODULE(flatbuffer_size_wrapper_pybind, m) {
  m.doc() = "FlatbufferSize";

  py::class_<anet_runtime::FlatbufferSizeWrapper>(m, "FlatbufferSize")
      .def(py::init([]() {
        return std::unique_ptr<anet_runtime::FlatbufferSizeWrapper>(
            new anet_runtime::FlatbufferSizeWrapper());
      }))
      .def("convertToJsonString",
           &anet_runtime::FlatbufferSizeWrapper::ConvertToJsonString);
}
