/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file device.hpp
 * @brief AnetAccel device representation
 **/

#ifndef _ANET_ACCEL_DEVICE_HPP_
#define _ANET_ACCEL_DEVICE_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/network_group.hpp"

#include <vector>
#include <memory>
#include <chrono>


/** anet_accel_rt namespace */
namespace anet_accel_rt
{


/** @defgroup group_type_definitions AnetAccelRT CPP API definitions
 *  @{
 */

class Device;
using NotificationCallback = std::function<void(Device &device, const anet_accel_notification_t &notification, void *opaque)>;

/** @} */ // end of group_type_definitions

/*! Represents the AnetAccel device (chip). */
class ANET_ACCEL_RTAPI Device
{
public:

    /** The device type */
    enum class Type {
        PCIE = 0,
        ETH,
        INTEGRATED
    };

    /** The device supported capabilities */
    struct Capabilities {
        bool power_measurements;
        bool current_measurements;
        bool temperature_measurements;
    };

    /**
     * Returns the device_id string on all available devices in the system.
     * The device id is a unique identitier for the device on the system.
     * 
     * @return Upon success, returns Expected of a vector of std::string containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note ethernet devices are not considered "devices in the system", so they are not scanned in this function.
     *       use :scan_eth for ethernet devices.
     */
    static Expected<std::vector<std::string>> scan();

    /**
     * Returns information on all available pcie devices in the system.
     * 
     * @return Upon success, returns Expected of a vector of ::anet_accel_pcie_device_info_t containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::vector<anet_accel_pcie_device_info_t>> scan_pcie();

    /**
     * Returns information on all available ethernet devices in the system.
     * 
     * @param[in] interface_name            The name of the network interface to scan.
     * @param[in] timeout                   The time in milliseconds to scan devices.
     * @return Upon success, returns Expected of a vector of ::anet_accel_eth_device_info_t containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::vector<anet_accel_eth_device_info_t>> scan_eth(const std::string &interface_name,
        std::chrono::milliseconds timeout);

    /**
     * Scans ethernet device by host address.
     * 
     * @param[in] host_address              The IP address of the network interface to scan.
     * @param[in] timeout                   The time in milliseconds to scan devices.
     * @return Upon success, returns Expected of a vector of ::anet_accel_eth_device_info_t containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::vector<anet_accel_eth_device_info_t>> scan_eth_by_host_address(const std::string &host_address,
        std::chrono::milliseconds timeout);

    /**
     * Creates a device. If there are more than one device detected in the system, an arbitrary device is returned.
     *
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create();

    /**
     * Creates a device by the given device id.
     *
     * @param[in] device_id  Device id string, can represent several device types:
     *                           [-] for pcie devices - pcie bdf (XXXX:XX:XX.X)
     *                           [-] for ethernet devices - ip address (xxx.xxx.xxx.xxx)
     *
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create(const std::string &device_id);

    /**
     * Creates pcie device. If there are more than one device detected in the system, an arbitrary pcie device is
     * returned.
     *
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create_pcie();

    /**
     * Creates a PCIe device by the given info.
     *
     * @param[in] device_info    Information about the device to open.
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create_pcie(const anet_accel_pcie_device_info_t &device_info);

    /**
     * Creates an ethernet device by the given info.
     *
     * @param[in] device_info   Information about the device to open.
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create_eth(const anet_accel_eth_device_info_t &device_info);

    /**
     * Creates an ethernet device by IP address.
     *
     * @param[in] ip_addr      The device IP address.
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create_eth(const std::string &ip_addr);

    /**
     * Creates an ethernet device by IP address, port number, timeout duration and max number of attempts
     *
     * @param[in] device_address The device IP address.
     * @param[in] port The port number that the device will use for the Ethernet communication.
     * @param[in] timeout_milliseconds  The time in milliseconds to scan devices.
     * @param[in] max_number_of_attempts  The number of attempts to find a device.
     * @return Upon success, returns Expected of a unique_ptr to Device object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<Device>> create_eth(const std::string &device_address, uint16_t port, uint32_t timeout_milliseconds, uint8_t max_number_of_attempts);

    /**
     * Parse PCIe device BDF string into anet_accel device info structure.
     *
     * @param[in] device_info_str   BDF device info, format \<domain\>.\<bus\>.\<device\>.\<func\>.
     * @return Upon success, returns Expected of ::anet_accel_pcie_device_info_t containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<anet_accel_pcie_device_info_t> parse_pcie_device_info(const std::string &device_info_str);

    /**
     * Returns a string of pcie device info.
     *
     * @param[in] device_info       A ::anet_accel_pcie_device_info_t containing the pcie device information.
     * @return Upon success, returns Expected of a string containing the information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::string> pcie_device_info_to_string(const anet_accel_pcie_device_info_t &device_info);

    /**
     * Returns the device type of the given device id string.
     *
     * @param[in] device_id       A std::string device id to check.
     * @return Upon success, returns Expected of the device type.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<Type> get_device_type(const std::string &device_id);

    /**
     * Checks if 2 device ids represents the same device.
     *
     * @param[in] first       A std::string first device id to check.
     * @param[in] second      A std::string second device id to check.
     * @return true if the device ids represents the same device.
     */
    static bool device_ids_equal(const std::string &first, const std::string &second);

    /**
     * Create the default configure params from an hef.
     *
     * @param[in] hef                         A reference to an Hef object to create configure params by
     * @return Upon success, returns Expected of a NetworkGroupsParamsMap (map of string and ConfiguredNetworkParams).
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<NetworkGroupsParamsMap> create_configure_params(Hef &hef) const;

    /**
     * Create the default configure params from an hef.
     *
     * @param[in] hef                         A reference to an Hef object to create configure params by
     * @param[in] network_group_name  Name of network_group to make configure params for.
     * @return Upon success, returns Expected of a NetworkGroupsParamsMap (map of string and ConfiguredNetworkParams).
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<ConfigureNetworkParams> create_configure_params(Hef &hef, const std::string &network_group_name) const;

    /**
     * Configure the device from an hef.
     *
     * @param[in] hef                         A reference to an Hef object to configure the device by.
     * @param[in] configure_params            A map of configured network group name and parameters.
     * @return Upon success, returns Expected of a vector of configured network groups.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<ConfiguredNetworkGroupVector> configure(Hef &hef,
        const NetworkGroupsParamsMap &configure_params={}) = 0;

    /**
     * Read data from the debug log buffer.
     *
     * @param[in] buffer            A buffer that would receive the debug log data.
     * @param[in] cpu_id            The cpu source of the debug log.
     * @return Upon success, returns Expected of the number of bytes that were read.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<size_t> read_log(MemoryView &buffer, anet_accel_cpu_id_t cpu_id) = 0;

    /**
     * Sends identify control to a AnetAccel device.
     *
     * @return Upon success, returns Expected of ::anet_accel_device_identity_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<anet_accel_device_identity_t> identify();

    /**
     * Receive information about the core cpu.
     * 
     * @return Upon success, returns Expected of ::anet_accel_core_information_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<anet_accel_core_information_t> core_identify();

    /**
     * Get extended device information about the AnetAccel device.
     *
     * @return Upon success, returns Expected of ::anet_accel_extended_device_information_t containing the extended information about the device.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<anet_accel_extended_device_information_t> get_extended_device_information();

    /**
     * Configure fw logger level and interface of sending.
     *
     * @param[in] level             The minimum logger level.
     * @param[in] interface_mask    Output interfaces (mix of ::anet_accel_fw_logger_interface_t).
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     */
    anet_accel_status set_fw_logger(anet_accel_fw_logger_level_t level, uint32_t interface_mask);

    /**
     * Change throttling state of temperature protection and overcurrent protection components.
     * In case that change throttling state of temperature protection didn't succeed,
     * the change throttling state of overcurrent protection is executed.
     *
     * @param[in] should_activate   Should be true to enable or false to disable.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     */
    anet_accel_status set_throttling_state(bool should_activate);

    /**
     * Writes data to device memory.
     * 
     * @param[in] address   The address data would be written to.
     * @param[in] data      A buffer that contains the data to be written to the memory.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    anet_accel_status write_memory(uint32_t address, const MemoryView &data);

    /**
     * Reads data from device memory.
     * 
     * @param[in] address   The address data would be read from.
     * @param[in] data      A buffer that receives the data read from memory.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */    
    anet_accel_status read_memory(uint32_t address, MemoryView &data);

    /**
     * Get current throttling state of temperature protection and overcurrent protection components.
     * If any throttling is enabled, the function return true.
     *
     * @return Upon success, returns Expected of @a bool, indicates whether the throttling state is active or not.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<bool> get_throttling_state();

    /**
     * Enable firmware watchdog.
     *
     * @param[in] cpu_id   A @a anet_accel_cpu_id_t indicating which CPU WD to enable.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     * @note Advanced API. Please use with care.
     */
    anet_accel_status wd_enable(anet_accel_cpu_id_t cpu_id);

    /**
     * Disable firmware watchdog.
     *
     * @param[in] cpu_id   A @a anet_accel_cpu_id_t indicating which CPU WD to disable.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     * @note Advanced API. Please use with care.
     */
    anet_accel_status wd_disable(anet_accel_cpu_id_t cpu_id);

    /**
     * Configure firmware watchdog.
     *
     * @param[in] cpu_id    A @a anet_accel_cpu_id_t indicating which CPU WD to configure.
     * @param[in] wd_cycles Number of cycles until watchdog is triggered.
     * @param[in] wd_mode   A @a anet_accel_watchdog_mode_t indicating which WD mode to configure.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     * @note Advanced API. Please use with care.
     */
    anet_accel_status wd_config(anet_accel_cpu_id_t cpu_id, uint32_t wd_cycles, anet_accel_watchdog_mode_t wd_mode);

    /**
     * Read the FW previous system state.
     *
     * @param[in] cpu_id    A @a anet_accel_cpu_id_t indicating which CPU to state to read.
     * @return Upon success, returns Expected of @a uint32_t indicating the previous system state.
     *         0 indicating external reset, 1 indicating WD HW reset,
     *         2 indicating WD SW reset, 3 indicating SW control reset.
     *         Otherwise, returns an ::anet_accel_status error.
     * @note Advanced API. Please use with care.
     */
    Expected<uint32_t> previous_system_state(anet_accel_cpu_id_t cpu_id);

    /**
     * Enable/Disable Pause frames.
     *
     * @param[in] rx_pause_frames_enable  Indicating whether to enable or disable pause frames.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     */
    anet_accel_status set_pause_frames(bool rx_pause_frames_enable);

    /**
     *  Read data from an I2C slave.
     *
     * @param[in] slave_config          The ::anet_accel_i2c_slave_config_t configuration of the slave.
     * @param[in] register_address      The address of the register from which the data will be read.
     * @param[in] data                  A buffer that would store the read data.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     */
    anet_accel_status i2c_read(const anet_accel_i2c_slave_config_t &slave_config, uint32_t register_address, MemoryView &data);

    /**
     *  Write data to an I2C slave.
     *
     * @param[in] slave_config          The ::anet_accel_i2c_slave_config_t configuration of the slave.
     * @param[in] register_address      The address of the register to which the data will be written.
     * @param[in] data                  A buffer that contains the data to be written to the slave.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
     */
    anet_accel_status i2c_write(const anet_accel_i2c_slave_config_t &slave_config, uint32_t register_address, const MemoryView &data);

    /**
     * Perform a single power measurement.
     * 
     * @param[in]   dvm                Which DVM will be measured. Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) will be different according to the board: <br>
     *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for EVB is an approximation to the total power consumption of the chip in PCIe setups.
     *                                 It sums ::ANET_ACCEL_DVM_OPTIONS_VDD_CORE, ::ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD and ::ANET_ACCEL_DVM_OPTIONS_AVDD_H.
     *                                 Only ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER can be measured with this option.
     *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for platforms supporting current monitoring (such as M.2 and mPCIe): OVERCURRENT_PROTECTION.
     * @param[in]   measurement_type   The type of the measurement. Choosing ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO
     *                                 will select the default value according to the supported features.
     * @return Upon success, returns @a float32_t measurement. Measured units are determined due to ::anet_accel_power_measurement_types_t.
     *         Otherwise, returns a ::anet_accel_status error.
     */
    virtual Expected<float32_t> power_measurement(anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type);

    /**
     * Start performing a long power measurement.
     * 
     * @param[in]   averaging_factor     Number of samples per time period, sensor configuration value.
     * @param[in]   sampling_period      Related conversion time, sensor configuration value.
     *                                   The sensor samples the power every sampling_period {us} and averages every
     *                                   averaging_factor samples. The sensor provides a new value every: (2 * sampling_period * averaging_factor){ms}.
     *                                   The firmware wakes up every interval_milliseconds {ms} and checks the sensor.
     *                                   If there is a new value to read from the sensor, the firmware reads it.
     *                                   Note that the average calculated by the firmware is 'average of averages',
     *                                   because it averages values that have already been averaged by the sensor.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status start_power_measurement(anet_accel_averaging_factor_t averaging_factor, anet_accel_sampling_period_t sampling_period);


    /**
     * Set parameters for long power measurement.
     * 
     * @param[in]   buffer_index       A ::anet_accel_measurement_buffer_index_t represents the buffer on the firmware the data would be saved at.
     *                                 Should match the one passed to 'Device::get_power_measurement'.
     * @param[in]   dvm                Which DVM will be measured. Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) will be different according to the board: <br>
     *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for EVB is an approximation to the total power consumption of the chip in PCIe setups.
     *                                 It sums ::ANET_ACCEL_DVM_OPTIONS_VDD_CORE, ::ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD and ::ANET_ACCEL_DVM_OPTIONS_AVDD_H.
     *                                 Only ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER can be measured with this option.
     *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for platforms supporting current monitoring (such as M.2 and mPCIe): OVERCURRENT_PROTECTION.
     * @param[in]   measurement_type   The type of the measurement. Choosing ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO
     *                                 will select the default value according to the supported features.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status set_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type);

    /**
     * Read measured power from a long power measurement
     * 
     * @param[in]   buffer_index          A ::anet_accel_measurement_buffer_index_t represents the buffer on the firmware the data would be saved at.
     *                                    Should match the one passed to 'Device::set_power_measurement'.
     * @param[in]   should_clear          Flag indicating if the results saved at the firmware will be deleted after reading.
     * @return Upon success, returns @a anet_accel_power_measurement_data_t. Measured units are determined due to ::anet_accel_power_measurement_types_t
     *         passed to 'Device::set_power_measurement'. Otherwise, returns a ::anet_accel_status error.
     */
    virtual Expected<anet_accel_power_measurement_data_t> get_power_measurement(anet_accel_measurement_buffer_index_t buffer_index, bool should_clear);

    /**
     * Stop performing a long power measurement.
     * 
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status stop_power_measurement();

    /**
     * Get temperature information on the device
     *
     * @return Upon success, returns @a anet_accel_chip_temperature_info_t, containing temperature information on the device.
     *         Otherwise, returns a ::anet_accel_status error.
     * @note Temperature in Celsius of the 2 internal temperature sensors (TS).
     */
    virtual Expected<anet_accel_chip_temperature_info_t> get_chip_temperature();

    /**
     * Gets health stats of the AnetAccel device.
     *
     * @return Upon success, returns @a anet_accel_health_stats_t, containing health information.
     *         Otherwise, returns a ::anet_accel_status error.
     * @note Supported only on AnetAccel-10/AnetAccel-15 devices running on Linux.
     */
    virtual Expected<anet_accel_health_stats_t> query_health_stats();

    /**
     * Gets performance stats of the AnetAccel device, and of the system it is connected to.
     *
     * @return Upon success, returns @a anet_accel_performance_stats_t, containing performance information.
     *         Otherwise, returns a ::anet_accel_status error.
     * @note Supported only on AnetAccel-10/AnetAccel-15 devices running on Linux.
     */
    virtual Expected<anet_accel_performance_stats_t> query_performance_stats();

    /**
     * Reset device.
     * 
     * @param[in] mode      The mode of the reset.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     * @note Calling this function while running other operations on the device (including inference) will
     * lead to unexpected results!
     * @note The object used to call this function is not to be used after calling this function!
     * A new instance should be created.
     */
    virtual anet_accel_status reset(anet_accel_reset_device_mode_t mode) = 0;

    /**
     * Sets a callback to be called when a notification with ID @a notification_id will be received.
     *
     * @param[in] func                  The callback function to be called.
     * @param[in] notification_id       The ID of the notification.
     * @param[in] opaque                User specific data.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status set_notification_callback(const NotificationCallback &func, anet_accel_notification_id_t notification_id,
        void *opaque) = 0;

    /**
     * Removes a previously set callback with ID @a notification_id.
     *
     * @param[in] notification_id       The ID of the notification to remove.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status remove_notification_callback(anet_accel_notification_id_t notification_id) = 0;

    /**
     *  Test chip memories using BIST.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     * @note Cannot be called during inference!
     */
    anet_accel_status test_chip_memories();

    /**
     *  Set  chip sleep state..
     * @note This is an advanced API. Please be advised not to use this API, unless supported by AnetAccel.
     *
     * @param[in]     sleep_state    The requested sleep state of the chip
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    anet_accel_status set_sleep_state(anet_accel_sleep_state_t sleep_state);

    /**
     *  Update the firmware of a AnetAccel device.
     * 
     * @param[in] firmware_binary       The firmware code to be updated to the device.
     * @param[in] should_reset          Bool indicating whether to reset the device after updating.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     * @note Calling this function while running other operations on the device (including inference) will
     * lead to unexpected results!
     * @note The object used to call this function is not to be used after calling this function!
     * A new instance should be created.
     */
    virtual anet_accel_status firmware_update(const MemoryView &firmware_binary, bool should_reset) = 0;

    /**
     *  Update the second stage binary.
     * 
     * @param[in] second_stage_binary           The SSB code to be updated to the device.
     * @param[in] second_stage_binary_length    The length of the SSB to be updated.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     * @note Calling this function while running other operations on the device (including inference) will
     * lead to unexpected results!
     * @note The object used to call this function is not to be used after calling this function!
     * A new instance should be created.
     */
    virtual anet_accel_status second_stage_update(uint8_t *second_stage_binary, uint32_t second_stage_binary_length) = 0;

    /**
     * Store sensor configuration to AnetAccel chip flash memory.
     *
     * @param[in] section_index         Flash section index to write to. [0-6]
     * @param[in] sensor_type           Sensor type.
     * @param[in] reset_config_size     Size of reset configuration.
     * @param[in] config_height         Configuration resolution height.
     * @param[in] config_width          Configuration resolution width.
     * @param[in] config_fps            Configuration FPS.
     * @param[in] config_file_path      Sensor configuration file path.
     * @param[in] config_name           Sensor configuration name.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status store_sensor_config(uint32_t section_index, anet_accel_sensor_types_t sensor_type,
        uint32_t reset_config_size, uint16_t config_height, uint16_t config_width, uint16_t config_fps,
        const std::string &config_file_path, const std::string &config_name) = 0;
    
    /**
     * Store sensor ISP configuration to AnetAccel chip flash memory.
     *
     * @param[in] reset_config_size                 Size of reset configuration.
     * @param[in] config_height                     Configuration resolution height.
     * @param[in] config_width                      Configuration resolution width.
     * @param[in] config_fps                        Configuration FPS.
     * @param[in] isp_static_config_file_path       ISP static configuration file path.
     * @param[in] isp_runtime_config_file_path      ISP runtime configuration file path.
     * @param[in] config_name                       Sensor configuration name.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status store_isp_config(uint32_t reset_config_size, uint16_t config_height, uint16_t config_width, uint16_t config_fps,
        const std::string &isp_static_config_file_path, const std::string &isp_runtime_config_file_path, const std::string &config_name) = 0;
    
    /**
     * Gets the sections information of the sensor.
     *
     * @return Upon success, returns Expected of a buffer containing the sensor's sections information.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<Buffer> sensor_get_sections_info() = 0;

    /**
     * Dump config of given section index into a csv file.
     *
     * @param[in] section_index         Flash section index to load config from. [0-7]
     * @param[in] config_file_path      File path to dump section configuration into.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status sensor_dump_config(uint32_t section_index, const std::string &config_file_path) = 0;

    /**
     * Set the I2C bus to which the sensor of the specified type is connected.
     *
     * @param[in] sensor_type           The sensor type.
     * @param[in] bus_index             The I2C bus index of the sensor.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status sensor_set_i2c_bus_index(anet_accel_sensor_types_t sensor_type, uint32_t bus_index) = 0;

    /**
     * Load the configuration with I2C in the section index.
     *
     * @param[in] section_index         Flash section index to load config from. [0-6]
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status sensor_load_and_start_config(uint32_t section_index) = 0;

    /**
     * Reset the sensor that is related to the section index config.
     *
     * @param[in] section_index         Flash section index to load config from. [0-6]
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status sensor_reset(uint32_t section_index) = 0;

    /**
     * Set a generic I2C slave for sensor usage.
     *
     * @param[in] slave_address         The address of the i2c slave.
     * @param[in] offset_size           Slave offset size (in bytes).
     * @param[in] bus_index             The bus number the i2c slave is connected to.
     * @param[in] should_hold_bus       Should hold the bus during the read.
     * @param[in] slave_endianness      BIG_ENDIAN or LITTEL_ENDIAN.
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status sensor_set_generic_i2c_slave(uint16_t slave_address, uint8_t offset_size, uint8_t bus_index,
        uint8_t should_hold_bus, uint8_t slave_endianness) = 0;

    /**
     * Reads board configuration from device.
     * 
     * @return Upon success, returns Expected of a buffer containing the data read.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */  
    virtual Expected<Buffer> read_board_config() = 0;

    /**
     * Write board configuration to device
     * 
     * @param[in] buffer        A buffer that contains the data to be written .
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */  
    virtual anet_accel_status write_board_config(const MemoryView &buffer) = 0;

    /**
     * Gets firmware user configuration information from device.
     * 
     * @return Upon success, returns Expected of ::anet_accel_fw_user_config_information_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */  
    virtual Expected<anet_accel_fw_user_config_information_t> examine_user_config() = 0;

    /**
     * Reads firmware user configuration from device.
     * 
     * @return Upon success, returns Expected of a buffer containing the data read.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<Buffer> read_user_config() = 0;

    /**
     * Write firmware user configuration to device.
     * 
     * @param[in] buffer        A buffer that contains the data to be written .
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */  
    virtual anet_accel_status write_user_config(const MemoryView &buffer) = 0;

    /**
     * Erase firmware user configuration from the device.
     * 
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status erase_user_config() = 0;

    /**
     * Gets the device architecture.
     * 
     * @return Upon success, returns Expected of ::anet_accel_device_architecture_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<anet_accel_device_architecture_t> get_architecture() const = 0;

    /**
     * Gets the device type.
     * 
     * @return Upon success, returns Type. Otherwise, returns a ::anet_accel_status error.
     */
    Type get_type() const;

    /**
     * Gets the device id.
     * 
     * @return An identification string of the device.
     *      For Pcie device, returns the BDF.
     *      For Ethernet device, returns the IP address.
     *      For Core device, returns "Core".
     */
    virtual const char* get_dev_id() const = 0;

    /**
     * Gets the stream's default interface.
     * 
     * @return Upon success, returns Expected of ::anet_accel_stream_interface_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<anet_accel_stream_interface_t> get_default_streams_interface() const;

    /**
     * @return true if the stream's interface is supported, false otherwise.
     */
    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t &stream_interface) const = 0;

    /**
     * Maps the buffer pointed to by @a address for DMA transfers to/from this device, in the specified
     * @a data_direction.
     * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
     * apparent when the buffer is reused multiple times across different async operations.
     *
     * For high level API (aka InferModel), buffers bound using ConfiguredInferModel::Bindings::InferStream::set_buffer
     * can be mapped.
     *
     * For low level API (aka InputStream/OutputStream), buffers passed to InputStream::write_async and
     * OutputStream::read_async can be mapped.
     *
     * @param[in] address       The address of the buffer to be mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
     *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     *
     * @note The DMA mapping will be released upon calling dma_unmap() with @a address, @a size and @a data_direction, or
     *       when the @a VDevice object is destroyed.
     * @note The buffer pointed to by @a address cannot be released until it is unmapped (via dma_unmap() or @a Device
     *       destruction).
     */
    virtual anet_accel_status dma_map(void *address, size_t size, anet_accel_dma_buffer_direction_t direction);

    /**
     * Un-maps a buffer buffer pointed to by @a address for DMA transfers to/from this device, in the direction
     * @a direction.
     *
     * @param[in] address       The address of the buffer to be un-mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status dma_unmap(void *address, size_t size, anet_accel_dma_buffer_direction_t direction);

    /**
     * Maps the dmabuf represented by the file descriptor @a dmabuf_fd for DMA transfers to/from this device, in the specified
     * @a data_direction.
     * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
     * apparent when the buffer is reused multiple times across different async operations.
     *
     * For high level API (aka InferModel), buffers bound using ConfiguredInferModel::Bindings::InferStream::set_buffer
     * can be mapped.
     *
     * For low level API (aka InputStream/OutputStream), buffers passed to InputStream::write_async and
     * OutputStream::read_async can be mapped.
     *
     * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
     *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     *
     * @note The DMA mapping will be released upon calling dma_unmap() with @a dmabuf_fd, @a size and @a data_direction, or
     *       when the @a Device object is destroyed.
     */
    virtual anet_accel_status dma_map_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction);

    /**
     * Un-maps a dmabuf buffer represented by the file descriptor @a dmabuf_fd for DMA transfers to/from this device, in the direction
     * @a direction.
     *
     * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be un-mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status dma_unmap_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction);

    /**
     * Gets a struct specifying the device's capabilities.
     *
     * @return Upon success, returns Expected of Capabilities.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<Capabilities> get_capabilities();

    virtual anet_accel_status direct_write_memory(uint32_t address, const void *buffer, uint32_t size);
    virtual anet_accel_status direct_read_memory(uint32_t address, void *buffer, uint32_t size);
    anet_accel_status set_overcurrent_state(bool should_activate);
    Expected<bool> get_overcurrent_state();
    Expected<anet_accel_health_info_t> get_health_information();
    // Returns a vector of the number of dynamic contexts per network group
    // The sum of the number of contexts will fit in uint8_t
    Expected<std::vector<uint8_t>> get_number_of_dynamic_contexts_per_network_group();
    Expected<Buffer> download_context_action_list(uint32_t network_group_id, uint8_t context_type,
        uint16_t context_index, uint32_t *base_address, uint32_t *batch_counter, uint32_t *idle_time_local, uint16_t max_size = 10000);
    // The batch configured is reset between network groups
    anet_accel_status set_context_action_list_timestamp_batch(uint16_t batch_index);
    anet_accel_status set_context_switch_breakpoint(uint8_t breakpoint_id, bool break_at_any_network_group_index,
        uint8_t network_group_index, bool break_at_any_batch_index, uint16_t batch_index,  bool break_at_any_context_index,
        uint16_t context_index, bool break_at_any_action_index, uint16_t action_index);
    anet_accel_status continue_context_switch_breakpoint(uint8_t breakpoint_id);
    anet_accel_status clear_context_switch_breakpoint(uint8_t breakpoint_id);
    Expected<uint8_t> get_context_switch_breakpoint_status(uint8_t breakpoint_id);

    virtual anet_accel_status before_fork() = 0;
    virtual anet_accel_status after_fork_in_parent() = 0;
    virtual anet_accel_status after_fork_in_child() = 0;

    virtual ~Device() = default;
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    Device(Device &&) = delete;
    Device &operator=(Device &&other) = delete;

protected:
    Device(Type type);

    static Expected<std::unique_ptr<Device>> create_core();

    virtual anet_accel_status wait_for_wakeup() = 0;
    anet_accel_status fw_interact(uint8_t *request_buffer, size_t request_size, uint8_t *response_buffer);
    virtual anet_accel_status fw_interact_impl(uint8_t *request_buffer, size_t request_size, uint8_t *response_buffer) = 0;
    // Update the state of the fw, as seen by this device
    anet_accel_status update_fw_state();

    Type m_type;
    bool m_is_control_version_supported;
    anet_accel_device_architecture_t m_device_architecture;

private:
    virtual Expected<bool> has_INA231();
    bool is_control_version_supported();

    friend class Control;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_DEVICE_HPP_ */
