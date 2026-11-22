/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file expected.hpp
 * @brief Expected type for libanet_accelpp, wrapping tl::expected with anet_accelpp_status
 **/

#ifndef _ANET_ACCELPP_EXPECTED_HPP_
#define _ANET_ACCELPP_EXPECTED_HPP_

#include <tl/expected.hpp>
#include "status.h"

namespace anet_accelpp {

template<typename T>
using Expected = tl::expected<T, anet_accelpp_status>;

using Unexpected = tl::unexpected<anet_accelpp_status>;

inline Unexpected make_unexpected(anet_accelpp_status status)
{
    return Unexpected(status);
}

} // namespace anet_accelpp

#endif /* _ANET_ACCELPP_EXPECTED_HPP_ */
