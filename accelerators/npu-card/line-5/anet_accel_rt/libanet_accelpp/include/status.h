/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file status.h
 * @brief Status codes for libanet_accelpp
 **/

#ifndef _ANET_ACCELPP_STATUS_H_
#define _ANET_ACCELPP_STATUS_H_

#include <limits.h>

/** @defgroup group_anet_accelpp_defines AnetAccelPP API definitions
 *  @{
 */

/** AnetAccelPP return codes */
#define ANET_ACCELPP_STATUS_VARIABLES\
    ANET_ACCELPP_STATUS__X(0,  ANET_ACCELPP_SUCCESS              /*!< Success - No error */)\
    ANET_ACCELPP_STATUS__X(1,  ANET_ACCELPP_INVALID_ARGUMENT     /*!< Invalid argument passed to function */)\
    ANET_ACCELPP_STATUS__X(2,  ANET_ACCELPP_OUT_OF_HOST_MEMORY   /*!< Cannot allocate more memory at host */)\
    ANET_ACCELPP_STATUS__X(3,  ANET_ACCELPP_UNINITIALIZED        /*!< Not initialized */)\

typedef enum {
#define ANET_ACCELPP_STATUS__X(value, name) name = value,
    ANET_ACCELPP_STATUS_VARIABLES
#undef ANET_ACCELPP_STATUS__X

    /** Must be last */
    ANET_ACCELPP_STATUS_COUNT,

    /** Max enum value to maintain ABI integrity */
    ANET_ACCELPP_STATUS_MAX_ENUM      = INT_MAX
} anet_accelpp_status;

/** @} */

#endif /* _ANET_ACCELPP_STATUS_H_ */
