/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pcie_device_hrpc_client.hpp
 * @brief Pcie Device HRPC client, represents the user's handle to the Device object (held in the anet_accel_rt server)
 **/

#ifndef ANET_ACCEL_PCIE_DEVICE_HRPC_CLIENT_HPP_
#define ANET_ACCEL_PCIE_DEVICE_HRPC_CLIENT_HPP_

#include "anet_accel/device.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "hrpc/client.hpp"
#include "rpc_callbacks/rpc_callbacks_dispatcher.hpp"


namespace anet_accel_rt
{

class PcieDeviceHrpcClient : public Device {
public:
    static Expected<std::unique_ptr<PcieDeviceHrpcClient>> create(const std::string &device_id);
    static Expected<std::unique_ptr<PcieDeviceHrpcClient>> create(const std::string &device_id,
        std::shared_ptr<Client> client);

    PcieDeviceHrpcClient(const std::string &device_id, std::shared_ptr<Client> client, uint32_t handle,
        std::shared_ptr<ClientCallbackDispatcher> callback_dispatcher) :
        Device(Device::Type::PCIE), m_device_id(device_id), m_client(client), m_handle(handle), m_callback_dispatcher(callback_dispatcher) {}
    virtual ~PcieDeviceHrpcClient();

    virtual Expected<ConfiguredNetworkGroupVector> configure(Hef &/*hef*/,
        const NetworkGroupsParamsMap &configure_params={}) override { (void)configure_params; return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual Expected<size_t> read_log(MemoryView &/*buffer*/, anet_accel_cpu_id_t /*cpu_id*/) override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status reset(anet_accel_reset_device_mode_t mode) override;
    virtual anet_accel_status firmware_update(const MemoryView &/*firmware_binary*/, bool /*should_reset*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status second_stage_update(uint8_t */*second_stage_binary*/, uint32_t /*second_stage_binary_length*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status store_sensor_config(uint32_t /*section_index*/, anet_accel_sensor_types_t /*sensor_type*/,
        uint32_t /*reset_config_size*/, uint16_t /*config_height*/, uint16_t /*config_width*/, uint16_t /*config_fps*/,
        const std::string &/*config_file_path*/, const std::string &/*config_name*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status store_isp_config(uint32_t /*reset_config_size*/, uint16_t /*config_height*/, uint16_t /*config_width*/, uint16_t /*config_fps*/,
        const std::string &/*isp_static_config_file_path*/, const std::string &/*isp_runtime_config_file_path*/, const std::string &/*config_name*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual Expected<Buffer> sensor_get_sections_info() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status sensor_dump_config(uint32_t /*section_index*/, const std::string &/*config_file_path*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status sensor_set_i2c_bus_index(anet_accel_sensor_types_t /*sensor_type*/, uint32_t /*bus_index*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status sensor_load_and_start_config(uint32_t /*section_index*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status sensor_reset(uint32_t /*section_index*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status sensor_set_generic_i2c_slave(uint16_t /*slave_address*/, uint8_t /*offset_size*/, uint8_t /*bus_index*/,
        uint8_t /*should_hold_bus*/, uint8_t /*slave_endianness*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual Expected<Buffer> read_board_config() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status write_board_config(const MemoryView &/*buffer*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual Expected<anet_accel_fw_user_config_information_t> examine_user_config() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual Expected<Buffer> read_user_config() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status write_user_config(const MemoryView &/*buffer*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual anet_accel_status erase_user_config() override { return ANET_ACCEL_NOT_IMPLEMENTED; }
    virtual const char* get_dev_id() const override { return m_device_id.c_str(); }
    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t &/*stream_interface*/) const override { return false; }

    virtual anet_accel_status wait_for_wakeup() override { return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED); }
    virtual anet_accel_status fw_interact_impl(uint8_t */*request_buffer*/, size_t /*request_size*/,
                                          uint8_t */*response_buffer*/) override { return ANET_ACCEL_NOT_IMPLEMENTED; }

    virtual Expected<anet_accel_device_identity_t> identify() override;
    virtual Expected<anet_accel_extended_device_information_t> get_extended_device_information() override;
    virtual Expected<anet_accel_chip_temperature_info_t> get_chip_temperature() override;
    virtual Expected<anet_accel_health_stats_t> query_health_stats() override;
    virtual Expected<anet_accel_performance_stats_t> query_performance_stats() override;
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

private:
    static Expected<std::shared_ptr<Client>> get_connected_client(const std::string &device_id);
    static Expected<rpc_object_handle_t> create_remote_device(std::shared_ptr<Client> client);

    std::string m_device_id;
    std::shared_ptr<Client> m_client;
    uint32_t m_handle;
    std::shared_ptr<ClientCallbackDispatcher> m_callback_dispatcher;
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_PCIE_DEVICE_HRPC_CLIENT_HPP_ */
