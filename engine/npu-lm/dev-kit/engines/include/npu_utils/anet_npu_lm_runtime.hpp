// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file anet_npu_lm_runtime.hpp
/// \brief Neutral NPU-runtime namespace alias (anet_npu_lm_rt) selecting the active
///        backend at build time. ANET_NPU_LM_USE_HRX=ON maps anet_npu_lm_rt to the hrx C++
///        shim (over libhrx); otherwise anet_npu_lm_rt maps to XRT. Engine sources use
///        anet_npu_lm_rt:: so a single tree compiles against either runtime.
#pragma once

#if defined(ANET_NPU_LM_USE_HRX)
#include "hrx_cpp/hrx_cpp.hpp"
namespace anet_npu_lm_rt = hrx;
#else
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include "xrt/xrt_bo.h"
#include "xrt/experimental/xrt_kernel.h"
namespace anet_npu_lm_rt = xrt;
#endif
