/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdma_device.hpp
 * @brief Base class for devices that uses vdma and comunicate using AnetAccelRTDriver
 *
 **/

#ifndef ANET_ACCEL_VDMA_DEVICE_H_
#define ANET_ACCEL_VDMA_DEVICE_H_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"

#include "device_common/device_internal.hpp"
#include "network_group/network_group_internal.hpp"
#include "vdma/channel/interrupts_dispatcher.hpp"
#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "core_op/resource_manager/cache_manager.hpp"

namespace anet_accel_rt
{

class VdmaDevice : public DeviceBase {
public:
    virtual ~VdmaDevice();

    virtual anet_accel_status wait_for_wakeup() override;
    virtual void shutdown_core_ops() override;
    virtual anet_accel_reset_device_mode_t get_default_reset_mode() override;
    anet_accel_status mark_as_used();
    virtual Expected<size_t> read_log(MemoryView &buffer, anet_accel_cpu_id_t cpu_id, bool should_clear = false) override;

    AnetAccelRTDriver &get_driver()
    {
        return std::ref(*m_driver);
    };

    virtual const char* get_dev_id() const override final
    {
        // m_driver.device_id() is reference. Hence, returning c_str is safe.
        return m_driver->device_id().c_str();
    };

    size_t get_amount_of_sram_used() const
    {
        return m_amount_of_sram_used;
    }

    void set_amount_of_sram_used(size_t new_amount_of_sram_used)
    {
        m_amount_of_sram_used = new_amount_of_sram_used;
    }

    ExpectedRef<vdma::InterruptsDispatcher> get_vdma_interrupts_dispatcher();

    virtual anet_accel_status dma_map(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_map_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;

    static anet_accel_status dma_map_impl(AnetAccelRTDriver &driver, void *address,
        size_t size, anet_accel_dma_buffer_direction_t direction);
    static anet_accel_status dma_unmap_impl(AnetAccelRTDriver &driver, void *address,
        size_t size, anet_accel_dma_buffer_direction_t direction);
    static anet_accel_status dma_map_dmabuf_impl(AnetAccelRTDriver &driver, int dmabuf_fd,
        size_t size, anet_accel_dma_buffer_direction_t direction);
    static anet_accel_status dma_unmap_dmabuf_impl(AnetAccelRTDriver &driver, int dmabuf_fd,
        size_t size, anet_accel_dma_buffer_direction_t direction);

protected:
    VdmaDevice(std::unique_ptr<AnetAccelRTDriver> &&driver, Type type, anet_accel_status &status);

    virtual Expected<D2H_EVENT_MESSAGE_t> read_notification() override;
    virtual anet_accel_status disable_notifications() override;
    virtual anet_accel_status fw_interact_impl(uint8_t *request_buffer, size_t request_size,
        uint8_t *response_buffer, size_t *response_size, anet_accel_cpu_id_t cpu_id) override;
    virtual Expected<ConfiguredNetworkGroupVector> add_hef(Hef &hef, const NetworkGroupsParamsMap &configure_params) override;

    std::unique_ptr<AnetAccelRTDriver> m_driver;
    CacheManagerPtr m_cache_manager;
    // TODO - HRT-13234, move to DeviceBase
    std::vector<std::weak_ptr<CoreOp>> m_core_ops;

    // The vdma interrupts dispatcher contains a callback with a reference to the current activated network group
    // (reference to the ResourcesManager). Hence, it must be destroyed before the networks groups are destroyed.
    std::unique_ptr<vdma::InterruptsDispatcher> m_vdma_interrupts_dispatcher;

    ActiveCoreOpHolder m_active_core_op_holder;
    bool m_is_configured;

    size_t m_amount_of_sram_used;

private:
    Expected<std::shared_ptr<ConfiguredNetworkGroup>> create_configured_network_group(
        std::vector<std::shared_ptr<CoreOpMetadata>> &core_ops,
        Hef &hef, const ConfigureNetworkParams &config_params,
        uint8_t network_group_index);
    anet_accel_status clear_configured_apps();
    Expected<ConfiguredNetworkGroupVector> create_networks_group_vector(Hef &hef, const NetworkGroupsParamsMap &configure_params);
    Expected<std::vector<std::shared_ptr<CoreOpMetadata>>> create_core_ops_metadata(Hef &hef, const std::string &network_group_name,
        uint32_t partial_clusters_layout_bitmap);
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_VDMA_DEVICE_H_ */
