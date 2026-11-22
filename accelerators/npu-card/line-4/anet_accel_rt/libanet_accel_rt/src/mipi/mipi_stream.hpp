/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file mipi_stream.hpp
 * @brief MIPI stream definition.
 *
 * MipiInputStream is defined which will give the option to infer with data from a MIPI interface/sensor.
 **/

#ifndef ANET_ACCEL_MIPI_STREAM_H_
#define ANET_ACCEL_MIPI_STREAM_H_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/event.hpp"

#include "stream_common/stream_internal.hpp"


namespace anet_accel_rt
{

class MipiInputStream : public InputStreamBase {
private:
    MipiInputStream(Device &device, const CONTROL_PROTOCOL__mipi_input_config_params_t &mipi_params,
        EventPtr &&core_op_activated_event, const LayerInfo &layer_info, anet_accel_status &status);

    static CONTROL_PROTOCOL__mipi_input_config_params_t anet_accel_mipi_params_to_control_mipi_params(
        const anet_accel_mipi_input_stream_params_t &params);

    Device &m_device;
    bool m_is_stream_activated;
    CONTROL_PROTOCOL__mipi_input_config_params_t m_mipi_input_params;

protected:
    virtual anet_accel_status write_impl(const MemoryView &buffer) override;
    virtual anet_accel_status set_timeout(std::chrono::milliseconds timeout) { (void)timeout; return ANET_ACCEL_INVALID_OPERATION; };

public:
    static Expected<std::unique_ptr<MipiInputStream>> create(Device &device,
        const LayerInfo &edge_layer, const anet_accel_mipi_input_stream_params_t &params,
        EventPtr core_op_activated_event);
    virtual ~MipiInputStream();

    virtual anet_accel_status set_buffer_mode(StreamBufferMode buffer_mode) override
    {
        CHECK(buffer_mode == StreamBufferMode::OWNING, ANET_ACCEL_INVALID_ARGUMENT,
            "Mipi streams supports only sync api");
        return ANET_ACCEL_SUCCESS;
    }

    virtual anet_accel_status activate_stream() override;
    virtual anet_accel_status deactivate_stream() override;
    virtual anet_accel_stream_interface_t get_interface() const override { return ANET_ACCEL_STREAM_INTERFACE_MIPI; }
    virtual std::chrono::milliseconds get_timeout() const override;
    virtual anet_accel_status abort_impl() override;
    virtual anet_accel_status clear_abort_impl() override;
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_MIPI_STREAM_H_ */
