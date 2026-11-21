/*!
 * Copyright (c) 2023 by Contributors
 * \file pybuffer_frame.h
 * \brief Data structure to enable zero-copy exchange in Python
 */

#ifndef ANET_TREES_PYBUFFER_FRAME_H_
#define ANET_TREES_PYBUFFER_FRAME_H_

#include <cstddef>
#include <type_traits>

#include <anet_trees/c_api.h>

namespace anet_trees {

using PyBufferFrame = AnetTreesPyBufferFrame;

static_assert(std::is_pod<PyBufferFrame>::value, "PyBufferFrame must be a POD type");

}  // namespace anet_trees

#endif  // ANET_TREES_PYBUFFER_FRAME_H_
