#pragma once

#include "openvino/core/visibility.hpp"

#ifdef anet_lm_EXPORTS
#    define ANET_LM_EXPORTS OPENVINO_CORE_EXPORTS
#else
#    define ANET_LM_EXPORTS OPENVINO_CORE_IMPORTS
#endif  // anet_lm_EXPORTS
