#ifndef ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_H_
#define ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_H_

#include <string>

#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/util.h"

namespace anet_runtime {
namespace micro {

std::string FlatBufferSizeToJsonString(
    const uint8_t* buffer, const flatbuffers::TypeTable* type_table);

}  // namespace micro

using micro::FlatBufferSizeToJsonString;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TOOLS_ANET_RUNTIME_SIZE_SRC_FLATBUFFER_SIZE_H_
