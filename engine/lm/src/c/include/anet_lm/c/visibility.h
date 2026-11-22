// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef ANET_LM_EXTERN_C
#    ifdef __cplusplus
#        define ANET_LM_EXTERN_C extern "C"
#    else
#        define ANET_LM_EXTERN_C
#    endif
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#    ifdef anet_lm_c_EXPORTS
#        define ANET_LM_C_EXPORTS ANET_LM_EXTERN_C __declspec(dllexport)
#    else
#        define ANET_LM_C_EXPORTS ANET_LM_EXTERN_C __declspec(dllimport)
#    endif
#elif defined(__GNUC__) && (__GNUC__ >= 4) || defined(__clang__)
#    ifdef anet_lm_c_EXPORTS
#        define ANET_LM_C_EXPORTS ANET_LM_EXTERN_C __attribute__((visibility("default")))
#    else
#        define ANET_LM_C_EXPORTS ANET_LM_EXTERN_C __attribute__((visibility("default")))
#    endif
#else
#    define ANET_LM_C_EXPORTS ANET_LM_EXTERN_C
#endif
