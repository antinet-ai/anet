/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file platform.h
 * @brief Platform dependent definitions for libanet_accelpp
 **/

#ifndef _ANET_ACCELPP_PLATFORM_H_
#define _ANET_ACCELPP_PLATFORM_H_

/** Exported symbols define */

#if defined(_MSC_VER)
#if defined(_ANET_ACCELPP_EXPORTING)
#define ANET_ACCELPPAPI __declspec(dllexport)
#else
#define ANET_ACCELPPAPI __declspec(dllimport)
#endif
#else
#define ANET_ACCELPPAPI __attribute__ ((visibility ("default")))
#endif

#endif /* _ANET_ACCELPP_PLATFORM_H_ */
