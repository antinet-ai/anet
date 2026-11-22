/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_server.hpp
 * @brief RPC AnetAccelRt Server Header
 **/

#ifndef ANET_ACCEL_RT_SERVER_HPP_
#define ANET_ACCEL_RT_SERVER_HPP_

#include "hrpc/server.hpp"
#include "cng_buffer_pool.hpp"
#include "anet_accel/infer_model.hpp"
#include "utils/thread_safe_map.hpp"
#include "common/object_pool.hpp"

namespace anet_accel_rt
{

using infer_model_handle_t = uint32_t;
using VDevicePtr = std::shared_ptr<VDevice>;

using KvCacheGuard = std::unique_lock<std::timed_mutex>;
class KvCacheFlag final
{
public:
    static Expected<KvCacheGuard> acquire();

    KvCacheFlag() = delete;

private:
    static std::timed_mutex m_mutex;
};

class VDeviceManager final
{
public:
    VDeviceManager() = default;

    Expected<VDevicePtr> create_vdevice(const anet_accel_vdevice_params_t &params, uint32_t client_id);
    Expected<VDevicePtr> create_vdevice_for_genai(const anet_accel_vdevice_params_t &params, uint32_t client_id);

    void mark_vdevice_for_close(uint32_t client_id);
    void remove_vdevice(uint32_t client_id);

private:
    anet_accel_status wait_for_vdevice_ready(uint32_t client_id, std::unique_lock<std::mutex> &lock);
    Expected<VDevicePtr> create_vdevice_internal(const anet_accel_vdevice_params_t &params, uint32_t client_id,
        std::unique_lock<std::mutex> &lock);

    std::string m_active_vdevice_group_id = ANET_ACCEL_UNIQUE_VDEVICE_GROUP_ID;
    std::set<uint32_t> m_active_clients_with_vdevice;
    std::set<uint32_t> m_pending_close_clients_with_vdevice;
    std::queue<uint32_t> m_requesting_clients_queue;
    std::mutex m_vdevice_clients_mutex;
    std::condition_variable m_vdevice_clients_cv;
};

struct RunAsyncInfo
{
    ConfiguredInferModel::Bindings bindings;
    std::vector<Pooled<Buffer>> buffer_inputs;
    std::vector<Pooled<Buffer>> buffer_outputs;
    std::vector<std::shared_ptr<FileDescriptor>> fd_inputs;
    std::vector<std::shared_ptr<FileDescriptor>> fd_outputs;
};

class Server;
class ConfiguredInferModelRunAsyncHandler;
class AnetAccelRTServer : public Server {
public:
    static Expected<std::unique_ptr<AnetAccelRTServer>> create_unique(const std::string& device_id);
    explicit AnetAccelRTServer(std::shared_ptr<ConnectionContext> connection_context, std::shared_ptr<std::mutex> write_mutex,
        bool is_unix_socket) : Server(connection_context, write_mutex, [this] (uint32_t client_id) {
            m_vdevice_manager->mark_vdevice_for_close(client_id);
        }), m_is_unix_socket(is_unix_socket), m_vdevice_manager(std::make_shared<VDeviceManager>()) {}

    virtual ~AnetAccelRTServer() = default;

    void cleanup_cim_buffer_pools(const std::vector<uint32_t> &cim_handles);
    Expected<Dispatcher> create_dispatcher();

    anet_accel_status handle_vdevice_create(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_vdevice_destroy(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_infer_model_destroy(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_infer_model_create_configured_infer_model(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_destroy(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_set_scheduler_timeout(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_set_scheduler_threshold(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_set_scheduler_priority(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_get_hw_latency_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_activate(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_deactivate(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_shutdown(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_update_cache_offset(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_init_cache(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_finalize_cache(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_get_cache_buffers(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_configured_infer_model_update_cache_buffer(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_create(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_destroy(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_identify(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_extended_info(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_chip_temperature(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_query_health_stats(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_query_performance_stats(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_power_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_set_power_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_start_power_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_power_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_stop_power_measurement(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_architecture(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_set_notification_callback(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_remove_notification_callback(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_fetch_logs(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_system_reset(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_current_limit(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_supported_clock_frequencies(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_set_nominal_clock_frequency(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_default_nominal_clock_frequency(const MemoryView&, ClientConnectionPtr,
        ResponseWriter);
    anet_accel_status handle_device_get_nominal_clock_frequency(const MemoryView&, ClientConnectionPtr, ResponseWriter);
    anet_accel_status handle_device_get_current_clock_frequency(const MemoryView&, ClientConnectionPtr, ResponseWriter);

    friend class ConfiguredInferModelRunAsyncHandler;
    friend class ConfiguredInferModelRunAsyncForDurationHandler;

    // For other servers to register their vdevice to the AnetAccelRTServer's VDeviceManager
    std::shared_ptr<VDeviceManager> vdevice_manager() {
        return m_vdevice_manager;
    }

private:
    virtual anet_accel_status cleanup_client_resources(ClientConnectionPtr client_connection) override;
    void cleanup_infer_model_infos(const std::vector<uint32_t> &infer_model_handles);

    std::unordered_map<uint32_t, uint32_t> m_infer_model_to_info_id;
    ThreadSafeMap<uint32_t, std::shared_ptr<ServerNetworkGroupBufferPool>> m_buffer_pool_per_cim;
    ThreadSafeMap<uint32_t, ObjectPoolPtr<RunAsyncInfo>> m_run_async_info_per_cim;
    const bool m_is_unix_socket;
    std::shared_ptr<VDeviceManager> m_vdevice_manager;
};

class AnetAccelRTServerActionHandler : public ActionHandler {
public:
    AnetAccelRTServerActionHandler(AnetAccelRTServer &server) : m_server(server) {}
    virtual ~AnetAccelRTServerActionHandler() = default;

protected:
    AnetAccelRTServer &m_server;
};

class VDeviceCreateInferModelHandler final : public AnetAccelRTServerActionHandler {
public:
    VDeviceCreateInferModelHandler(AnetAccelRTServer &server) : AnetAccelRTServerActionHandler(server) {}
    virtual anet_accel_status parse_request(const MemoryView &request, ClientConnectionPtr client_connection) override;
    virtual anet_accel_status do_action(ResponseWriter response_writer) override;

private:
    uint32_t m_vdevice_handle;
    std::string m_name;
    BufferPtr m_hef_buffer;
    uint32_t m_client_id;
};

class ConfiguredInferModelRunAsyncHandler final : public AnetAccelRTServerActionHandler {
public:
    ConfiguredInferModelRunAsyncHandler(AnetAccelRTServer &server) : AnetAccelRTServerActionHandler(server) {}
    virtual anet_accel_status parse_request(const MemoryView &request, ClientConnectionPtr client_connection) override;
    virtual anet_accel_status do_action(ResponseWriter response_writer) override;

private:
    Pooled<RunAsyncInfo> m_run_async_info;
    uint32_t m_configured_infer_model_handle;
};

class ConfiguredInferModelRunAsyncForDurationHandler final : public AnetAccelRTServerActionHandler {
public:
    ConfiguredInferModelRunAsyncForDurationHandler(AnetAccelRTServer &server) : AnetAccelRTServerActionHandler(server),
        m_configured_infer_model_handle(0), m_duration_ms(0), m_sleep_between_frames_ms(0) {}
    virtual anet_accel_status parse_request(const MemoryView &request, ClientConnectionPtr client_connection) override;
    virtual anet_accel_status do_action(ResponseWriter response_writer) override;

private:
    Pooled<RunAsyncInfo> m_run_async_info;
    uint32_t m_configured_infer_model_handle;
    uint32_t m_duration_ms;
    uint32_t m_sleep_between_frames_ms;
};

class DeviceEchoBufferHandler final : public AnetAccelRTServerActionHandler {
public:
    DeviceEchoBufferHandler(AnetAccelRTServer &server) : AnetAccelRTServerActionHandler(server) {}
    virtual anet_accel_status parse_request(const MemoryView &request, ClientConnectionPtr client_connection) override;
    virtual anet_accel_status do_action(ResponseWriter response_writer) override;

private:
    inline static BufferPtr m_buffer = nullptr;
};

} // namespace anet_accel_rt

#endif // ANET_ACCEL_RT_SERVER_HPP_
