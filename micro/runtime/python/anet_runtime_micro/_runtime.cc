#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "python/anet_runtime_micro/interpreter_wrapper.h"
#include "python/anet_runtime_micro/pybind11_lib.h"

namespace py = pybind11;
using anet_runtime::InterpreterWrapper;

PYBIND11_MODULE(_runtime, m) {
  m.doc() = "Antinet micro runtime Runtime Extension";
  py::enum_<anet_runtime::InterpreterConfig>(m, "PythonInterpreterConfig")
      .value("kAllocationRecording",
             anet_runtime::InterpreterConfig::kAllocationRecording)
      .value("kPreserveAllTensors",
             anet_runtime::InterpreterConfig::kPreserveAllTensors);
  py::class_<InterpreterWrapper>(m, "InterpreterWrapper")
      .def(py::init([](const py::bytes& data,
                       const std::vector<std::string>& registerers_by_name,
                       size_t arena_size, int num_resource_variables,
                       anet_runtime::InterpreterConfig config,
                       size_t alt_decompression_memory_size) {
        return std::unique_ptr<InterpreterWrapper>(new InterpreterWrapper(
            data.ptr(), registerers_by_name, arena_size, num_resource_variables,
            config, alt_decompression_memory_size));
      }))
      .def("PrintAllocations", &InterpreterWrapper::PrintAllocations)
      .def("Invoke", &InterpreterWrapper::Invoke)
      .def("Reset", &InterpreterWrapper::Reset)
      .def(
          "SetInputTensor",
          [](InterpreterWrapper& self, py::handle& x, size_t index) {
            self.SetInputTensor(x.ptr(), index);
          },
          py::arg("x"), py::arg("index"))
      .def(
          "GetOutputTensor",
          [](InterpreterWrapper& self, size_t index) {
            return anet_runtime::PyoOrThrow(self.GetOutputTensor(index));
          },
          py::arg("index"))
      .def(
          "GetInputTensorDetails",
          [](InterpreterWrapper& self, size_t index) {
            return anet_runtime::PyoOrThrow(self.GetInputTensorDetails(index));
          },
          py::arg("index"))
      .def(
          "GetTensor",
          [](InterpreterWrapper& self, size_t tensor_index,
             size_t subgraph_index = 0) {
            return anet_runtime::PyoOrThrow(
                self.GetTensor(tensor_index, subgraph_index));
          },
          py::arg("tensor_index"), py::arg("subgraph_index"))
      .def(
          "GetOutputTensorDetails",
          [](InterpreterWrapper& self, size_t index) {
            return anet_runtime::PyoOrThrow(self.GetOutputTensorDetails(index));
          },
          py::arg("index"));
}
