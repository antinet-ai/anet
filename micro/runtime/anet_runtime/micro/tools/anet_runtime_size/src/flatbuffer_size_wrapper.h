#ifndef ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_WRAPPER_H_
#define ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_WRAPPER_H_

#include <Python.h>

#include <string>

namespace anet_runtime {
namespace micro {

class FlatbufferSizeWrapper {
 public:
  FlatbufferSizeWrapper();
  ~FlatbufferSizeWrapper();

  std::string ConvertToJsonString(const char* in_flatbuffer);
};

}  // namespace micro

using micro::FlatbufferSizeWrapper;

}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_WRAPPER_H_
