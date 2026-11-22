/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdevice.hpp
 * @brief AnetAccel virtual device representation of multiple physical pcie devices
 **/

#ifndef _ANET_ACCEL_VDEVICE_HPP_
#define _ANET_ACCEL_VDEVICE_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/network_group.hpp"
#include "anet_accel/device.hpp"
#include "anet_accel/anet_accel_session.hpp"


/** anet_accel_rt namespace */
namespace anet_accel_rt
{

class InferModel;
/*! Represents a bundle of physical devices. */
class ANET_ACCEL_RTAPI VDevice
{
public:

    /**
     * Creates a vdevice.
     * 
     * @param[in]  params        A @a anet_accel_vdevice_params_t.
     * @return Upon success, returns Expected of a unique_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::unique_ptr<VDevice>> create(const anet_accel_vdevice_params_t &params);

    /**
     * Creates a vdevice.
     * 
     * @param[in]  params        A @a anet_accel_vdevice_params_t.
     * @return Upon success, returns Expected of a shared_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    static Expected<std::shared_ptr<VDevice>> create_shared(const anet_accel_vdevice_params_t &params);

    /**
     * Creates a vdevice.
     * 
     * @return Upon success, returns Expected of a unique_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note Calling this create method will apply default vdevice params.
     */
    static Expected<std::unique_ptr<VDevice>> create();

    /**
     * Creates a vdevice.
     * 
     * @return Upon success, returns Expected of a shared_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note Calling this create method will apply default vdevice params.
     */
    static Expected<std::shared_ptr<VDevice>> create_shared();

    /**
     * Creates a vdevice from the given phyiscal device ids.
     * 
     * @param[in]  device_ids        A vector of std::string, represents the device-ids from which to create the VDevice.
     * @return Upon success, returns Expected of a unique_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note Calling this create method will apply default vdevice params.
     */
    static Expected<std::unique_ptr<VDevice>> create(const std::vector<std::string> &device_ids);

    /**
     * Creates a vdevice from the given phyiscal device ids.
     * 
     * @param[in]  device_ids        A vector of std::string, represents the device-ids from which to create the VDevice.
     * @return Upon success, returns Expected of a shared_ptr to VDevice object.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note Calling this create method will apply default vdevice params.
     */
    static Expected<std::shared_ptr<VDevice>> create_shared(const std::vector<std::string> &device_ids);

    /**
     * Configures the vdevice from an hef.
     *
     * @param[in] hef                         A reference to an Hef object to configure the vdevice by.
     * @param[in] configure_params            A map of configured network group name and parameters.
     * @return Upon success, returns Expected of a vector of configured network groups.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<ConfiguredNetworkGroupVector> configure(Hef &hef,
        const NetworkGroupsParamsMap &configure_params={}) = 0;

    /**
     * Creates the infer model from an hef
     *
     * @param[in] hef_path                    A string of an hef file.
     * @param[in] name                        A string of the model name (optional).
     * @return Upon success, returns Expected of a shared pointer of infer model.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(const std::string &hef_path,
        const std::string &name = "");

    /**
     * Creates the infer model from an hef buffer
     *
     * @param[in] hef_buffer                  A pointer to a buffer containing the hef file.
     * @param[in] name                        A string of the model name (optional).
     * @return Upon success, returns Expected of a shared pointer of infer model.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note During Hef creation, the hef_buffer's content is copied to an internal buffer.
     */
    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(const MemoryView hef_buffer,
        const std::string &name = "");

    /**
     * Creates the infer model from an hef buffer
     *
     * @param[in] hef_buffer                  A pointer to a buffer containing the hef file.
     * @param[in] name                        A string of the model name (optional).
     * @return Upon success, returns Expected of a shared pointer of infer model.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(std::shared_ptr<Buffer> hef_buffer,
        const std::string &name = "");

    /**
     * Creates the infer model from an hef
     *
     * @param[in] hef                         A Hef object
     * @param[in] name                        A string of the model name (optional).
     * @return Upon success, returns Expected of a shared pointer of infer model.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<std::shared_ptr<InferModel>> create_infer_model(Hef hef,
        const std::string &name = "");

    /**
     * Gets the underlying physical devices.
     * 
     * @return Upon success, returns Expected of a vector of device objects.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     * @note The returned physical devices are held in the scope of @a vdevice.
     */
    virtual Expected<std::vector<std::reference_wrapper<Device>>> get_physical_devices() const = 0;

    /**
     * Gets the physical device IDs.
     * 
     * @return Upon success, returns Expected of a vector of std::string device ids objects.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<std::vector<std::string>> get_physical_devices_ids() const = 0;

    /**
     * Gets the stream's default interface.
     *
     * @return Upon success, returns Expected of ::anet_accel_stream_interface_t.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    virtual Expected<anet_accel_stream_interface_t> get_default_streams_interface() const = 0;

    /**
     * Create the default configure params from an hef.
     *
     * @param[in] hef                A reference to an Hef object to create configure params by
     * @return Upon success, returns Expected of a NetworkGroupsParamsMap (map of string and ConfiguredNetworkParams).
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<NetworkGroupsParamsMap> create_configure_params(Hef &hef) const;

    /**
     * Create the default configure params from an hef.
     *
     * @param[in] hef                         A reference to an Hef object to create configure params by
     * @param[in] network_group_name          Name of network_group to make configure params for.
     * @return Upon success, returns Expected of a ConfigureNetworkParams.
     *         Otherwise, returns Unexpected of ::anet_accel_status error.
     */
    Expected<ConfigureNetworkParams> create_configure_params(Hef &hef, const std::string &network_group_name) const;

    /**
     * Maps the buffer pointed to by @a address for DMA transfers to/from this vdevice, in the specified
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
     * @note The buffer pointed to by @a address cannot be released until it is unmapped (via dma_unmap() or @a VDevice
     *       destruction).
     */
    virtual anet_accel_status dma_map(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) = 0;

    /**
     * Un-maps a buffer buffer pointed to by @a address for DMA transfers to/from this vdevice, in the direction
     * @a direction.
     *
     * @param[in] address       The address of the buffer to be un-mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status dma_unmap(void *address, size_t size, anet_accel_dma_buffer_direction_t direction) = 0;

    /**
     * Maps the dmabuf represented by the file descriptor @a dmabuf_fd for DMA transfers to/from this vdevice, in the specified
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
     * @note The DMA mapping will be released upon calling dma_unmap_dmabuf() with @a dmabuf_fd, @a size and @a data_direction, or
     *       when the @a VDevice object is destroyed.
     */
    virtual anet_accel_status dma_map_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) = 0;

    /**
     * Un-maps a dmabuf buffer represented by the file descriptor @a dmabuf_fd for DMA transfers to/from this vdevice, in the direction
     * @a direction.
     *
     * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be un-mapped.
     * @param[in] size          The buffer's size in bytes.
     * @param[in] direction     The direction of the mapping.
     *
     * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
     */
    virtual anet_accel_status dma_unmap_dmabuf(int dmabuf_fd, size_t size, anet_accel_dma_buffer_direction_t direction) = 0;

    const anet_accel_vdevice_params_t& get_params() const {
        return m_params;
    }

    virtual Expected<std::shared_ptr<Session>> create_session(uint16_t connection_port) const;

    virtual anet_accel_status before_fork();
    virtual anet_accel_status after_fork_in_parent();
    virtual anet_accel_status after_fork_in_child();

    virtual ~VDevice() = default;
    VDevice(const VDevice &) = delete;
    VDevice &operator=(const VDevice &) = delete;
    VDevice(VDevice &&) = delete;
    VDevice &operator=(VDevice &&other) = delete;

protected:
    VDevice(const anet_accel_vdevice_params_t &params) : m_params(params)
        {};

    anet_accel_vdevice_params_t m_params;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VDEVICE_HPP_ */
