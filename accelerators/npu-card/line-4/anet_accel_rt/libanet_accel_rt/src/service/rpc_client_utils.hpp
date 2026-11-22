/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file rpc_client_utils.hpp
 * @brief Utility functions for rpc client communication
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_RT_RPC_CLIENT_UTILS_HPP_
#define _ANET_ACCEL_ANET_ACCEL_RT_RPC_CLIENT_UTILS_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt_defaults.hpp"

#include "utils/shared_resource_manager.hpp"

#include "common/async_thread.hpp"
#include "common/os_utils.hpp"

#include "anet_accel_rt_rpc_client.hpp"
#include "rpc/rpc_definitions.hpp"

#include <chrono>

namespace anet_accel_rt
{

class AnetAccelRtRpcClientUtils final
{
public:
    static Expected<std::shared_ptr<AnetAccelRtRpcClientUtils>> create_shared()
    {
        auto ptr = make_shared_nothrow<AnetAccelRtRpcClientUtils>();
        CHECK_NOT_NULL_AS_EXPECTED(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

        return ptr;
    }

    static Expected<std::shared_ptr<AnetAccelRtRpcClientUtils>> get_instance(uint32_t handle)
    {
        auto &manager = SharedResourceManager<std::string, AnetAccelRtRpcClientUtils>::get_instance();
        TRY(auto instance, manager.resource_lookup(handle));

        return instance;
    }

    AnetAccelRtRpcClientUtils() :
        m_mutex(std::make_shared<std::mutex>())
    {
        auto status = init_keep_alive_shutdown_event();
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__ERROR("Failed to initialize RPC Client's keep-alive shutdown event with status {}", status);
        }
    }

    static void decrease_ref_count(uint32_t handle)
    {
        SharedResourceManager<std::string, AnetAccelRtRpcClientUtils>::get_instance().release_resource(handle);
    }

    ~AnetAccelRtRpcClientUtils()
    {
        stop_keep_alive_thread();
    }

    static Expected<std::unique_ptr<AnetAccelRtRpcClient>> create_client()
    {
        auto channel = grpc::CreateChannel(anet_accel_rt::ANET_ACCEL_RT_SERVICE_ADDRESS, grpc::InsecureChannelCredentials());
        CHECK_AS_EXPECTED(channel != nullptr, ANET_ACCEL_INTERNAL_FAILURE);
        auto client = make_unique_nothrow<AnetAccelRtRpcClient>(channel);
        CHECK_NOT_NULL_AS_EXPECTED(client, ANET_ACCEL_INTERNAL_FAILURE);
        return client;
    }

    static Expected<uint32_t> init_client_service_communication()
    {
        TRY(auto handle, get_handle());
        TRY(auto instance, get_instance(handle));
        CHECK_EXPECTED(instance->init_client_service_communication_impl());

        return handle;
    }

    void before_fork()
    {
        stop_keep_alive_thread();
    }

    anet_accel_status after_fork_in_parent()
    {
        m_keep_alive_shutdown_event->reset();
        std::unique_lock<std::mutex> lock(*m_mutex);
        if (m_initialized) {
            return start_keep_alive_thread();
        }
        return ANET_ACCEL_SUCCESS;
    }

    anet_accel_status after_fork_in_child()
    {
        m_mutex = std::make_shared<std::mutex>();
        auto status = init_keep_alive_shutdown_event();
        CHECK_SUCCESS(status);

        std::unique_lock<std::mutex> lock(*m_mutex);
        if (m_initialized) {
            m_pid = OsUtils::get_curr_pid();
            return start_keep_alive_thread();
        }
        return ANET_ACCEL_SUCCESS;
    }

private:
    static Expected<uint32_t> get_handle()
    {
        auto &manager = SharedResourceManager<std::string, AnetAccelRtRpcClientUtils>::get_instance();
        auto create = []() {
            return create_shared();
        };
        TRY(auto expected_handle, manager.register_resource("SHARED_SERVICE_UTILS", create));

        return expected_handle;
    }

    anet_accel_status init_client_service_communication_impl()
    {
        std::unique_lock<std::mutex> lock(*m_mutex);
        if (!m_initialized) {
            // Create client
            auto channel = grpc::CreateChannel(anet_accel_rt::ANET_ACCEL_RT_SERVICE_ADDRESS, grpc::InsecureChannelCredentials());
            auto client = make_unique_nothrow<AnetAccelRtRpcClient>(channel);
            CHECK_NOT_NULL(client, ANET_ACCEL_OUT_OF_HOST_MEMORY);

            // Check service version
            auto reply = client->get_service_version();
            CHECK_EXPECTED_AS_STATUS(reply);
            anet_accel_version_t client_version = {};
            auto status = anet_accel_get_library_version(&client_version);
            CHECK_SUCCESS(status);
            auto service_version = reply.value();
            auto are_equal = [](auto version1, auto version2) {
                return version1.major == version2.major
                    && version1.minor == version2.minor
                    && version1.revision == version2.revision;
            };
            CHECK(are_equal(service_version, client_version), ANET_ACCEL_INVALID_SERVICE_VERSION, "Invalid libanet_accel_rt version on service: "
                "client version {}.{}.{}, service version {}.{}.{}",
                service_version.major, service_version.minor, service_version.revision,
                client_version.major, client_version.minor, client_version.revision);

            // Set pid
            m_pid = OsUtils::get_curr_pid();

            // Trigger client keep-alive
            status = start_keep_alive_thread();
            CHECK_SUCCESS(status);

            m_initialized = true;
        }
        return ANET_ACCEL_SUCCESS;
    }

    void stop_keep_alive_thread()
    {
        if (m_keep_alive_shutdown_event) {
            (void)m_keep_alive_shutdown_event->signal();
        }

        m_keep_alive_thread.reset();
    }

    anet_accel_status start_keep_alive_thread()
    {
        m_keep_alive_thread = make_unique_nothrow<AsyncThread<anet_accel_status>>("SVC_KEEPALIVE", [this] () {
            return this->keep_alive();
        });
        CHECK_NOT_NULL(m_keep_alive_thread, ANET_ACCEL_OUT_OF_HOST_MEMORY);
        return ANET_ACCEL_SUCCESS;
    }

    anet_accel_status keep_alive()
    {
        auto channel = grpc::CreateChannel(anet_accel_rt::ANET_ACCEL_RT_SERVICE_ADDRESS, grpc::InsecureChannelCredentials());
        auto client = make_unique_nothrow<AnetAccelRtRpcClient>(channel);
        CHECK_NOT_NULL(client, ANET_ACCEL_OUT_OF_HOST_MEMORY);

        while (true) {
            auto shutdown_status = m_keep_alive_shutdown_event->wait(anet_accel_rt::ANET_ACCEL_KEEPALIVE_INTERVAL / 2);
            if (ANET_ACCEL_TIMEOUT != shutdown_status) {
                // shutdown event is signal (or we have another error)
                return shutdown_status;
            }

            // keep alive interval
            auto status = client->client_keep_alive(m_pid);
            CHECK_SUCCESS(status);
        }
    }

    anet_accel_status init_keep_alive_shutdown_event()
    {
        auto shutdown_event_exp = Event::create_shared(Event::State::not_signalled);
        CHECK_EXPECTED_AS_STATUS(shutdown_event_exp);
        m_keep_alive_shutdown_event = shutdown_event_exp.release();

        return ANET_ACCEL_SUCCESS;
    }

    std::shared_ptr<std::mutex> m_mutex;
    AsyncThreadPtr<anet_accel_status> m_keep_alive_thread;
    bool m_initialized = false;
    uint32_t m_pid;
    EventPtr m_keep_alive_shutdown_event;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_RT_RPC_CLIENT_UTILS_HPP_ */