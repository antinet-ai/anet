#include "flatbuffer_size_wrapper.h"

#include <pybind11/pybind11.h>

#include "flatbuffer_size.h"
#include "anet_runtime/micro/schema/reflection/schema_generated.h"

namespace anet_runtime {
namespace micro {

FlatbufferSizeWrapper::~FlatbufferSizeWrapper() {}

FlatbufferSizeWrapper::FlatbufferSizeWrapper() {}

std::string FlatbufferSizeWrapper::ConvertToJsonString(
    const char* in_flatbuffer) {
  std::string output = anet_runtime::FlatBufferSizeToJsonString(
      reinterpret_cast<const uint8_t*>(in_flatbuffer),
      anet_runtime::ModelTypeTable());

  return output;
}

}  // namespace micro
}  // namespace anet_runtime
