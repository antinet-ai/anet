/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file device_hrpc_client.hpp
 * @brief Device HRPC client, represents the user's handle to the Device object (held in the anet_accel_rt server)
 **/

#ifndef ANET_ACCEL_DEVICE_HRPC_CLIENT_HPP_
#define ANET_ACCEL_DEVICE_HRPC_CLIENT_HPP_

#include "anet_accel/device.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "hrpc/client.hpp"
#include "rpc_callbacks/rpc_callbacks_dispatcher.hpp"


namespace anet_accel_rt
{

class DeviceHrpcClient : public Device {
public:
    static Expected<std::unique_ptr<Device>> create(const std::string &device_id);
    static Expected<std::unique_ptr<Device>> create(std::shared_ptr<Client> client);

    DeviceHrpcClient(std::shared_ptr<Client> client, uint32_t handle, std::shared_ptr<ClientCallbackDispatcher> callback_dispatcher) :
        Device(client->device_type()), m_device_id(client->device_id()), m_client(client), m_handle(handle), m_callback_dispatcher(callback_dispatcher) {}
    virtual ~DeviceHrpcClient();

    virtual Expected<ConfiguredNetworkGroupVector> configure(Hef &/*hef*/,
        const NetworkGroupsParamsMap &configure_params={}) override { (void)configure_params; return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual Expected<size_t> read_log(MemoryView &/*buffer*/, anet_accel_cpu_id_t /*cpu_id*/, bool /*should_clear*/ = false) override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status reset(anet_accel_reset_device_mode_t mode) override;
    virtual Expected<Buffer> read_board_config() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status write_board_config(const MemoryView &/*buffer*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual const char* get_dev_id() const override { return m_device_id.c_str(); }
    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t &/*stream_interface*/) const override { return false; }

    virtual anet_accel_status wait_for_wakeup() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status fw_interact_impl(uint8_t */*request_buffer*/, size_t /*request_size*/, uint8_t */*response_buffer*/,
                                          size_t */*response_size*/, anet_accel_cpu_id_t /*cpu_id*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }

    virtual Expected<anet_accel_device_identity_t> identify() override;
    virtual Expected<anet_accel_extended_device_information_t> get_extended_device_information() override;
    virtual Expected<anet_accel_chip_temperature_info_t> get_chip_temperature() override;
    virtual Expected<anet_accel_health_stats_t> query_health_stats() override;
    virtual Expected<anet_accel_performance_stats_t> query_performance_stats(std::chrono::milliseconds sampling_period = std::chrono::milliseconds(100)) override;
    virtual Expected<float32_t> power_measurement(anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type) override;
    virtual anet_accel_status start_power_measurement(anet_accel_averaging_factor_t averaging_factor, anet_accel_sampling_period_t sampling_period) override;
    virtual Expected<anet_accel_power_measurement_data_t> get_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, bool should_clear) override;
    virtual anet_accel_status set_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type) override;
    virtual anet_accel_status stop_power_measurement() override;
    virtual Expected<anet_accel_device_architecture_t> get_architecture() const override;
    virtual anet_accel_status set_notification_callback(const NotificationCallback &func, anet_accel_notification_id_t notification_id,
        void *opaque) override;
    virtual anet_accel_status remove_notification_callback(anet_accel_notification_id_t notification_id) override;

    virtual anet_accel_status dma_map(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_map_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;

    virtual anet_accel_status before_fork() override;
    virtual anet_accel_status after_fork_in_parent() override;
    virtual anet_accel_status after_fork_in_child() override;
    virtual anet_accel_status echo_buffer_async(const MemoryView buffer) override;

    virtual Expected<bool> has_power_sensor() override;
    virtual Expected<uint32_t> get_current_limit() override;
    virtual anet_accel_status get_supported_clock_frequencies(anet_accel_clock_domain_t domain, uint32_t *count,
        uint32_t *clocks_mhz) override;
    virtual anet_accel_status set_nominal_clock_frequency(anet_accel_clock_domain_t domain, uint32_t frequency_mhz) override;
    virtual Expected<uint32_t> get_default_nominal_clock_frequency(anet_accel_clock_domain_t domain) override;
    virtual Expected<uint32_t> get_nominal_clock_frequency(anet_accel_clock_domain_t domain) override;
    virtual Expected<uint32_t> get_current_clock_frequency(anet_accel_clock_domain_t domain) override;
    virtual Expected<size_t> fetch_logs(MemoryView buffer, anet_accel_log_type_t log_type, bool should_clear = false) override;

private:
    static Expected<std::shared_ptr<Client>> create_connected_client(const std::string &device_id);
    static Expected<rpc_object_handle_t> create_remote_device(std::shared_ptr<Client> client);

    std::string m_device_id;
    std::shared_ptr<Client> m_client;
    uint32_t m_handle;
    std::shared_ptr<ClientCallbackDispatcher> m_callback_dispatcher;
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_DEVICE_HRPC_CLIENT_HPP_ */
