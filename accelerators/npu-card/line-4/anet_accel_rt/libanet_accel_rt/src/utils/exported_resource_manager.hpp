/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file exported_resource_manager.hpp
 * @brief Holds resources that are exported via c-api
 **/

#ifndef _ANET_ACCEL_EXPORTED_RESOURCE_MANAGER_HPP_
#define _ANET_ACCEL_EXPORTED_RESOURCE_MANAGER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "common/logger_macros.hpp"
#include "common/utils.hpp"

#include <unordered_map>
#include <mutex>

namespace anet_accel_rt
{

// TODO: Merge ExportedResourceManager and SharedResourceManager (HRT-10317)
template<typename Resource, typename Key, typename Hash = std::hash<Key>>
class ExportedResourceManager final
{
public:
    static anet_accel_status register_resource(const Resource &resource, const Key &key)
    {
        return get_instance().register_resource_impl(resource, key);
    }

    static Expected<std::reference_wrapper<Resource>> get_resource(const Key &key)
    {
        return get_instance().get_resource_impl(key);
    }

    static anet_accel_status unregister_resource(const Key &key)
    {
        return get_instance().unregister_resource_impl(key);
    }

private:
    static ExportedResourceManager& get_instance()
    {
        static ExportedResourceManager instance;
        return instance;
    }

    anet_accel_status register_resource_impl(const Resource &resource, const Key &key)
    {
        std::lock_guard<std::mutex> lock_guard(m_mutex);

        auto it = m_storage.find(key);
        if (it != m_storage.end()) {
            LOGGER__TRACE("There's already a resource registered under key {}", key);
            return ANET_ACCEL_INVALID_ARGUMENT;
        }

        m_storage[key] = resource;
        return ANET_ACCEL_SUCCESS;
    }

    Expected<std::reference_wrapper<Resource>> get_resource_impl(const Key &key)
    {
        std::lock_guard<std::mutex> lock_guard(m_mutex);

        auto it = m_storage.find(key);
        if (it == m_storage.end()) {
            LOGGER__TRACE("Key {} not found in resource manager", key);
            return make_unexpected(ANET_ACCEL_NOT_FOUND);
        }

        return std::ref(it->second);
    }

    anet_accel_status unregister_resource_impl(const Key &key)
    {
        std::lock_guard<std::mutex> lock_guard(m_mutex);

        auto it = m_storage.find(key);
        if (it == m_storage.end()) {
            LOGGER__TRACE("Key {} not found in resource manager", key);
            return ANET_ACCEL_NOT_FOUND;
        }

        m_storage.erase(it);
        return ANET_ACCEL_SUCCESS;
    }

    std::mutex m_mutex;
    std::unordered_map<Key, Resource, Hash> m_storage;
};

template<typename Resource, typename Key, typename Hash  = std::hash<Key>>
class RegisteredResource final {
public:
    using Manager = ExportedResourceManager<Resource, Key, Hash>;

    static Expected<RegisteredResource> create(const Resource &resource, const Key &key)
    {
        anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
        RegisteredResource registered_resource(resource, key, status);
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__TRACE("Resource registration failed with status {}", status);
            return make_unexpected(status);
        }
        return registered_resource;
    }

    RegisteredResource(const Resource &resource, const Key &key, anet_accel_status &status) :
        m_key(key)
    {
        status = Manager::register_resource(resource, key);
        if (ANET_ACCEL_SUCCESS != status) {
            return;
        }
        m_should_release = true;
        status = ANET_ACCEL_SUCCESS;
    }

    ~RegisteredResource()
    {
        if (m_should_release) {
            Manager::unregister_resource(m_key);
        }
    }

    RegisteredResource(const RegisteredResource &) = delete;
    RegisteredResource& operator=(const RegisteredResource &) = delete;

    RegisteredResource(RegisteredResource &&other) :
        m_key(other.m_key),
        m_should_release(std::exchange(other.m_should_release, false))
    {}

    RegisteredResource& operator=(RegisteredResource &&other)
    {
        if (this != &other) {
            m_key = other.m_key;
            m_should_release = std::exchange(other.m_should_release, false);
        }
        return *this;
    }

private:
    Key m_key;
    bool m_should_release = false;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_EXPORTED_RESOURCE_MANAGER_HPP_ */
