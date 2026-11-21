/*!
 * Copyright (c) 2023 by Contributors
 * \file serializer.cc
 * \brief C API for functions to serialize model objects
 */

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/detail/file_utils.h>
#include <anet_trees/tree.h>

#include "./c_api_utils.h"

int AnetTreesSerializeModelToFile(AnetTreesModelHandle handle, char const* filename) {
  API_BEGIN();
  std::ofstream ofs = anet_trees::detail::OpenFileForWriteAsStream(filename);
  auto* model_ = static_cast<anet_trees::Model*>(handle);
  model_->SerializeToStream(ofs);
  API_END();
}

int AnetTreesDeserializeModelFromFile(char const* filename, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::ifstream ifs = anet_trees::detail::OpenFileForReadAsStream(filename);
  std::unique_ptr<anet_trees::Model> model = anet_trees::Model::DeserializeFromStream(ifs);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesSerializeModelToBytes(
    AnetTreesModelHandle handle, char const** out_bytes, std::size_t* out_bytes_len) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(handle);

  // Use buffer serialization (avoids ostringstream overhead)
  std::vector<char>& ret_buffer = anet_trees::c_api::ReturnValueStore::Get()->ret_buffer;
  ret_buffer = model_->SerializeToBuffer();

  *out_bytes = ret_buffer.data();
  *out_bytes_len = ret_buffer.size();
  API_END();
}

int AnetTreesDeserializeModelFromBytes(
    char const* bytes, std::size_t bytes_len, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::istringstream iss(std::string(bytes, bytes_len));
  iss.exceptions(std::ios::failbit | std::ios::badbit);  // Throw exception on failure
  std::unique_ptr<anet_trees::Model> model = anet_trees::Model::DeserializeFromStream(iss);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesSerializeModelToPyBuffer(
    AnetTreesModelHandle handle, AnetTreesPyBufferFrame** out_frames, size_t* out_num_frames) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(handle);
  std::vector<AnetTreesPyBufferFrame>& ret_frames
      = anet_trees::c_api::ReturnValueStore::Get()->ret_frames;
  ret_frames = model_->SerializeToPyBuffer();
  if (ret_frames.empty()) {
    *out_frames = nullptr;
    *out_num_frames = 0;
  } else {
    *out_frames = &ret_frames[0];
    *out_num_frames = ret_frames.size();
  }
  API_END();
}

int AnetTreesDeserializeModelFromPyBuffer(
    AnetTreesPyBufferFrame* frames, size_t num_frames, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::vector<AnetTreesPyBufferFrame> frames_(frames, frames + num_frames);
  auto model = anet_trees::Model::DeserializeFromPyBuffer(frames_);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}
