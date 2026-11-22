// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef ANET_NPU_LM_OVERRIDE_HPP
#define ANET_NPU_LM_OVERRIDE_HPP

/// \file anet_npu_lm_override.hpp
/// \brief Compile-time override points for a model's operator dispatch.
///
/// `ANET_NPU_LM_OVERRIDE(name, expr, ...)` expands to `expr`. A build that points
/// `ANET_NPU_LM_OVERRIDES` at a header may redefine it to dispatch on `name`; every
/// other build emits the code it would have emitted without the annotation.
///
///     g++ -DANET_NPU_LM_OVERRIDES='"iron_overrides.h"' ...
///
/// `name` is a token, not a string, so it costs nothing. The trailing
/// arguments carry values an override needs and the call itself does not. The
/// default expansion discards them unevaluated, so they must be free of side
/// effects, and a value computed only to be passed here belongs inside the
/// annotation too, or `-Wall` reports it unused.
///
/// A statement-position hook that only hands an override some context writes
/// `(void)0` as its expression.

#ifdef ANET_NPU_LM_OVERRIDES
#include ANET_NPU_LM_OVERRIDES
#endif

#ifndef ANET_NPU_LM_OVERRIDE
#define ANET_NPU_LM_OVERRIDE(name, expr, ...) (expr)
#endif

#endif  // ANET_NPU_LM_OVERRIDE_HPP
