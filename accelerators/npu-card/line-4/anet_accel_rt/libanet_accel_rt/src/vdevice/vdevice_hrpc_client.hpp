/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdevice_hrpc_client.hpp
 * @brief VDevice HRPC client, represents the user's handle to the VDevice object (held in the anet_accel_rt server)
 **/

#ifndef _ANET_ACCEL_VDEVICE_HRPC_CLIENT_HPP_
#define _ANET_ACCEL_VDEVICE_HRPC_CLIENT_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "hrpc/client.hpp"
#include "vdevice/vdevice_internal.hpp"
#include "rpc_callbacks/rpc_callbacks_dispatcher.hpp"
#include "vdma/pcie/pcie_device_hrpc_client.hpp"

namespace anet_accel_rt
{

class VDeviceHrpcClient : public VDevice
{
public:
    static Expected<std::unique_ptr<VDevice>> create(const anet_accel_vdevice_params_t &params);
    static Expected<std::vector<std::string>> get_device_ids(const anet_accel_vdevice_params_t &params);

    VDeviceHrpcClient(const anet_accel_vdevice_params_t &params, std::shared_ptr<Client> client, uint32_t handle,
        std::shared_ptr<ClientCallbackDispatcherManager> callback_dispatcher_manager,
        std::unique_ptr<PcieDeviceHrpcClient> &&device, std::string device_id)
        : VDevice(params), m_client(client), m_handle(handle), m_callback_dispatcher_manager(callback_dispatcher_manager),
            m_device(std::move(device)), m_device_id(device_id) {}

    VDeviceHrpcClient(VDeviceHrpcClient &&) = delete;
    VDeviceHrpcClient(const VDeviceHrpcClient &) = delete;
    VDeviceHrpcClient &operator=(VDeviceHrpcClient &&) = delete;
    VDeviceHrpcClient &operator=(const VDeviceHrpcClient &) = delete;
    virtual ~VDeviceHrpcClient();

    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(const std::string &hef_path,
        const std::string &name = "") override;
    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(const MemoryView hef_buffer,
        const std::string &name = "") override;
    virtual Expected<ConfiguredNetworkGroupVector> configure(Hef &hef, const NetworkGroupsParamsMap &configure_params={}) override;
    virtual Expected<std::vector<std::reference_wrapper<Device>>> get_physical_devices() const override;
    virtual Expected<std::vector<std::string>> get_physical_devices_ids() const override;
    virtual Expected<anet_accel_stream_interface_t> get_default_streams_interface() const override;
    virtual anet_accel_status dma_map(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_map_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;
    virtual anet_accel_status dma_unmap_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) override;

private:
    static Expected<std::tuple<std::shared_ptr<Client>, rpc_object_handle_t>>
        create_available_vdevice(const std::vector<std::string> &device_ids, const anet_accel_vdevice_params_t &params);

    std::shared_ptr<Client> m_client;
    uint32_t m_handle;
    std::shared_ptr<ClientCallbackDispatcherManager> m_callback_dispatcher_manager;
    std::unique_ptr<PcieDeviceHrpcClient> m_device;
    std::string m_device_id;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VDEVICE_HRPC_CLIENT_HPP_ */
