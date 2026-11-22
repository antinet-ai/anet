/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file virtual_alloc_guard.cpp
 * @brief Guard object for VirtualAlloc and VirtualFree
 **/

#include "virtual_alloc_guard.hpp"
#include "common/logger_macros.hpp"
#include "common/utils.hpp"

#include <memoryapi.h>
#include <winnt.h>
#include <errhandlingapi.h>

namespace anet_accel_rt
{

Expected<VirtualAllocGuard> VirtualAllocGuard::create(size_t size)
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    VirtualAllocGuard guard(size, status);
    CHECK_SUCCESS_AS_EXPECTED(status);
    return guard;
}

VirtualAllocGuard::VirtualAllocGuard(size_t size, anet_accel_status &status) :
    m_address(VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)),
    m_size(size)
{
    if (nullptr == m_address) {
        status = ANET_ACCEL_OUT_OF_HOST_MEMORY;
        return;
    }

    status = ANET_ACCEL_SUCCESS;
}

VirtualAllocGuard::~VirtualAllocGuard()
{
    if (nullptr != m_address) {
        // From msdn - when passing MEM_RELEASE to VirtualFree, 0 must be passed as size.
        static constexpr size_t ZERO_SIZE = 0;
        if (!VirtualFree(m_address, ZERO_SIZE, MEM_RELEASE)) {
            LOGGER__ERROR("VirtualFree failed with error {}", GetLastError());
        }
    }
}

} /* namespace anet_accel_rt */
