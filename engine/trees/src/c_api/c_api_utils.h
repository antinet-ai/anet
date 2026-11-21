/*!
 * Copyright (c) 2023 by Contributors
 * \file c_api_utils.h
 * \brief C API of AnetTrees, used for interfacing with other languages
 */
#ifndef SRC_C_API_C_API_UTILS_H_
#define SRC_C_API_C_API_UTILS_H_

#include <cstdint>
#include <string>
#include <vector>

#include <anet_trees/pybuffer_frame.h>
#include <anet_trees/thread_local.h>

namespace anet_trees::c_api {

/*! \brief When returning a complex object from a C API function, we
 *         store the object here and then return a pointer. The
 *         storage is thread-local static storage. */
struct ReturnValueEntry {
  std::string ret_str;
  std::vector<char> ret_buffer;  // Used by optimized SerializeToBuffer
  std::vector<std::uint32_t> ret_uint32_vec;
  std::vector<std::uint64_t> ret_uint64_vec;
  std::vector<anet_trees::PyBufferFrame> ret_frames;
};
using ReturnValueStore = ThreadLocalStore<ReturnValueEntry>;

}  // namespace anet_trees::c_api

#endif  // SRC_C_API_C_API_UTILS_H_
