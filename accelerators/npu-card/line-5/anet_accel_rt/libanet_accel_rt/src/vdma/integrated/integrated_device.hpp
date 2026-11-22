/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file integrated_device
 * @brief Device used by AnetAccel-15
 *
 **/

#ifndef _ANET_ACCEL_INTEGRATED_DEVICE_HPP_
#define _ANET_ACCEL_INTEGRATED_DEVICE_HPP_

#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "vdma/vdma_device.hpp"
#include "device_common/control_soc.hpp"

#include <memory>

#ifdef __linux__
#include <linux/gpio.h>
#endif


namespace anet_accel_rt

{
class IntegratedDevice : public VdmaDevice {
public:
    static bool is_loaded();
    static Expected<std::unique_ptr<IntegratedDevice>> create();

    virtual ~IntegratedDevice() = default;

    Expected<size_t> read_log(MemoryView &buffer, anet_accel_cpu_id_t cpu_id, bool should_clear = false) override;
    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t &stream_interface) const override;
    virtual Expected<anet_accel_chip_temperature_info_t> get_chip_temperature() override;
    virtual Expected<float32_t> power_measurement(
        anet_accel_dvm_options_t dvm,
        anet_accel_power_measurement_types_t measurement_type) override;
    virtual anet_accel_status start_power_measurement(
        anet_accel_averaging_factor_t averaging_factor,
        anet_accel_sampling_period_t sampling_period) override;
    virtual anet_accel_status set_power_measurement(
        anet_accel_measurement_buffer_index_t buffer_index,
        anet_accel_dvm_options_t dvm,
        anet_accel_power_measurement_types_t measurement_type) override;
    virtual Expected<anet_accel_power_measurement_data_t> get_power_measurement(
        anet_accel_measurement_buffer_index_t buffer_index,
        bool should_clear) override;
    virtual anet_accel_status stop_power_measurement() override;
    virtual Expected<anet_accel_extended_device_information_t> get_extended_device_information() override;

    static constexpr const char *DEVICE_ID = AnetAccelRTDriver::INTEGRATED_NNC_DEVICE_ID;
    virtual Expected<bool> has_power_sensor() override;
    virtual Expected<uint32_t> get_current_limit() override;
    virtual anet_accel_status get_supported_clock_frequencies(anet_accel_clock_domain_t domain, uint32_t *count,
        uint32_t *clocks_mhz) override;
    virtual anet_accel_status set_nominal_clock_frequency(anet_accel_clock_domain_t domain, uint32_t frequency_mhz) override;
    virtual Expected<uint32_t> get_default_nominal_clock_frequency(anet_accel_clock_domain_t domain) override;
    virtual Expected<uint32_t> get_nominal_clock_frequency(anet_accel_clock_domain_t domain) override;
    virtual Expected<uint32_t> get_current_clock_frequency(anet_accel_clock_domain_t domain) override;

protected:
    virtual anet_accel_status reset_impl(CONTROL_PROTOCOL__reset_type_t reset_type) override;

private:
    IntegratedDevice(std::unique_ptr<AnetAccelRTDriver> &&driver, anet_accel_status &status);
    std::shared_ptr<SocPowerMeasurement> m_power_measurement_data;

#if defined(__linux__) && defined(GPIO_V2_GET_LINE_IOCTL)
    class GpioReader final {
    public:
        GpioReader() : m_fd(-1), m_request_fd(-1) {}
        Expected<uint16_t> read();
        ~GpioReader();
    private:
        int m_fd;
        int m_request_fd;
    };
#endif
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_INTEGRATED_DEVICE_HPP_ */
