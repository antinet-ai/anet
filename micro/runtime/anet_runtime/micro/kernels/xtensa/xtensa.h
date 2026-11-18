#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_H_

#if defined(HIFIMINI)
#include <xtensa/tie/xt_hifi2.h>

#include "anet_runtime/micro/kernels/xtensa/fixedpoint_utils_hifimini.h"
#endif  // defined(HIFMINI)

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
#include "include/nnlib/xa_nnlib_api.h"
#include "include/nnlib/xa_nnlib_standards.h"

#define ALIGNED_SIZE(x, bytes) (((x) + (bytes - 1)) & (~(bytes - 1)))
#define ALIGN_PTR(x, bytes) ((((unsigned)(x)) + (bytes - 1)) & (~(bytes - 1)))
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

#if defined(VISION_P6)
#include "utils.h"
#include "vision_api.h"
#endif  // defined(VISION_P6)

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_H_
