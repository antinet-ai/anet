/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file named_mutex.hpp
 * @brief Named mutex guard
 **/

#ifndef _ANET_ACCEL_NAMED_MUTEX_HPP_
#define _ANET_ACCEL_NAMED_MUTEX_HPP_

#include "common/utils.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "common/logger_macros.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <mutex>
#include <unordered_map>
#else
#include "common/filesystem.hpp"
#endif

#include <memory>

namespace anet_accel_rt
{

class NamedMutex final
{
public:
    static Expected<std::shared_ptr<NamedMutex>> create(const std::string &path);

#if defined(_WIN32)
    NamedMutex(const std::string &path, HANDLE mutex_handle, std::shared_ptr<std::timed_mutex> in_process_mutex)
        : m_path(path), m_mutex_handle(mutex_handle), m_in_process_mutex(std::move(in_process_mutex)) {}
#else
    NamedMutex(const std::string &path, LockedFile &&locked_file) : m_path(path), m_locked_file(std::move(locked_file)) {}
#endif
    ~NamedMutex();

    const std::string &path() const { return m_path; }
    anet_accel_status lock(std::chrono::milliseconds timeout);
    anet_accel_status unlock();

private:
    const std::string m_path;

#if defined(_WIN32)
    HANDLE m_mutex_handle;
    std::shared_ptr<std::timed_mutex> m_in_process_mutex;
    static std::unordered_map<std::string, std::shared_ptr<std::timed_mutex>> m_shared_mutexes;
    static std::mutex m_map_mutex;
#else
    LockedFile m_locked_file;
#endif

public:
    class LockGuard final
    {
    public:
        static Expected<LockGuard> create(std::shared_ptr<NamedMutex> mutex, std::chrono::milliseconds timeout)
        {
            auto status = mutex->lock(timeout);
            CHECK_SUCCESS_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_TIMEOUT, status);
            return LockGuard(mutex);
        }

        LockGuard(std::shared_ptr<NamedMutex> mutex) : m_mutex(mutex) {}
        ~LockGuard()
        {
            if (nullptr == m_mutex) {
                return;
            }
            auto status = m_mutex->unlock();
            if (ANET_ACCEL_SUCCESS != status) {
                LOGGER__ERROR("Failed to unlock named mutex '{}': {}", m_mutex->path(), status);
            }
        }

        LockGuard &operator=(const LockGuard &other) = delete;
        LockGuard(const LockGuard &other) = delete;
        LockGuard &operator=(LockGuard &&other)
        {
            if (this != &other) {
                m_mutex = std::exchange(other.m_mutex, nullptr);
            }
            return *this;
        }
        LockGuard(LockGuard &&other) : m_mutex(std::exchange(other.m_mutex, nullptr)) {}

    private:
        std::shared_ptr<NamedMutex> m_mutex;
    };
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_NAMED_MUTEX_HPP_ */
