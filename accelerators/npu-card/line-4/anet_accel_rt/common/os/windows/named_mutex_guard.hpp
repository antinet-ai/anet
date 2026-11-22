/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file named_mutex_guard.hpp
 * @brief Named mutex guard
 **/

#ifndef _ANET_ACCEL_NAMED_MUTEX_GUARD_HPP_
#define _ANET_ACCEL_NAMED_MUTEX_GUARD_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include <string>
#include <memory>

namespace anet_accel_rt
{

class NamedMutexGuard
{
public:
    static Expected<std::unique_ptr<NamedMutexGuard>> create(const std::string &named_mutex);

    NamedMutexGuard(NamedMutexGuard &&) = delete;
    NamedMutexGuard(const NamedMutexGuard &) = delete;
    NamedMutexGuard &operator=(NamedMutexGuard &&) = delete;
    NamedMutexGuard &operator=(const NamedMutexGuard &) = delete;
    virtual ~NamedMutexGuard();

    NamedMutexGuard(HANDLE mutex_handle);
private:
    HANDLE m_mutex_handle;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_NAMED_MUTEX_GUARD_HPP_ */
