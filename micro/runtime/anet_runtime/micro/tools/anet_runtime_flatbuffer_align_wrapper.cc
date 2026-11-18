#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

#include "flatbuffers/util.h"
#include "anet_runtime/micro/schema/schema_generated.h"

namespace py = pybind11;

void align_anet_runtime_model(const char* input_file_name,
                        const char* output_file_name) {
  std::string model_file;
  // Read the file into a string using the included util API call:
  flatbuffers::LoadFile(input_file_name, false, &model_file);
  // Parse the string into a C++ class.  Model is the root object of a anet_runtime
  // flatbuffer file.
  const anet_runtime::Model* model = anet_runtime::GetModel(model_file.c_str());
  // A packed model is basically the file format mapped into memory.
  // Unpacking it and then packing it with the C++ API should yield
  // a file with the force_align attributes respected.
  // ModelT is just the unpacked version of the model file.
  anet_runtime::ModelT* unpacked_model = model->UnPack();
  flatbuffers::FlatBufferBuilder fbb;
  auto new_model = anet_runtime::Model::Pack(fbb, unpacked_model);
  fbb.Finish(new_model, anet_runtime::ModelIdentifier());
  flatbuffers::SaveFile(output_file_name,
                        reinterpret_cast<char*>(fbb.GetBufferPointer()),
                        fbb.GetSize(), /*binary*/ true);
}

PYBIND11_MODULE(anet_runtime_flatbuffer_align_wrapper, m) {
  m.doc() = "anet_runtime_flatbuffer_align_wrapper";
  m.def("align_anet_runtime_model", &align_anet_runtime_model,
        "Aligns the anet_runtime flatbuffer to (16), by unpacking and repacking via "
        "the flatbuffer C++ API.",
        py::arg("input_file_name"), py::arg("output_file_name"));
}
