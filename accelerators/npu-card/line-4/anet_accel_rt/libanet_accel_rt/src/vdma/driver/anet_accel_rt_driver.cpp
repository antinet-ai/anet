/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_driver.cpp
 * @brief Low level interface to PCI driver
 **/

#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "vdma/driver/os/driver_os_specific.hpp"

#include "common/logger_macros.hpp"
#include "common/utils.hpp"
#include "common/utils.hpp"
#include "anet_accel_ioctl_common.h"

#if defined(__linux__)
#include <sys/mman.h>
#elif defined(__QNX__)
#include <fcntl.h>
#include <sys/mman.h>
#elif defined(_WIN32)
#pragma comment(lib, "cfgmgr32.lib")
#else
#error "unsupported platform!"
#endif

namespace anet_accel_rt
{

static_assert(VDMA_CHANNELS_PER_ENGINE == MAX_VDMA_CHANNELS_PER_ENGINE, "Driver and libanet_accel_rt parameters mismatch");
static_assert(MAX_VDMA_ENGINES == MAX_VDMA_ENGINES_COUNT, "Driver and libanet_accel_rt parameters mismatch");
static_assert(MIN_D2H_CHANNEL_INDEX == VDMA_DEST_CHANNELS_START, "Driver and libanet_accel_rt parameters mismatch");
static_assert(ONGOING_TRANSFERS_SIZE == ANET_ACCEL_VDMA_MAX_ONGOING_TRANSFERS, "Driver and libanet_accel_rt parameters mismatch");
static_assert(MAX_IRQ_TIMESTAMPS_SIZE == CHANNEL_IRQ_TIMESTAMPS_SIZE, "Driver and libanet_accel_rt parameters mismatch");

static_assert(MAX_TRANSFER_BUFFERS_IN_REQUEST == ANET_ACCEL_MAX_BUFFERS_PER_SINGLE_TRANSFER, "Driver and libanet_accel_rt parameters mismatch");

static_assert(static_cast<int>(InterruptsDomain::NONE) == ANET_ACCEL_VDMA_INTERRUPTS_DOMAIN_NONE, "Driver and libanet_accel_rt parameters mismatch");
static_assert(static_cast<int>(InterruptsDomain::HOST) == ANET_ACCEL_VDMA_INTERRUPTS_DOMAIN_HOST, "Driver and libanet_accel_rt parameters mismatch");
static_assert(static_cast<int>(InterruptsDomain::DEVICE) == ANET_ACCEL_VDMA_INTERRUPTS_DOMAIN_DEVICE, "Driver and libanet_accel_rt parameters mismatch");
static_assert(static_cast<int>(InterruptsDomain::BOTH) ==
    (ANET_ACCEL_VDMA_INTERRUPTS_DOMAIN_DEVICE | ANET_ACCEL_VDMA_INTERRUPTS_DOMAIN_HOST), "Driver and libanet_accel_rt parameters mismatch");


static const std::string INTEGRATED_NNC_DRIVER_PATH = "/dev/hailo_integrated_nnc";
static const std::string PCIE_EP_DRIVER_PATH = "/dev/hailo_pci_ep";


#define _RUN_IOCTL(ioctl_code, ioctl_name, params) [&]() { \
    LOGGER__DEBUG("Running ioctl {}", ioctl_name); \
    auto __err = run_ioctl((ioctl_code), (params)); \
    return (0 == __err) ? ANET_ACCEL_SUCCESS : convert_errno_to_anet_accel_status(__err, ioctl_name); \
}()

#define RUN_IOCTL(ioctl, params) _RUN_IOCTL(ioctl, #ioctl, params)

#define RUN_AND_CHECK_IOCTL_RESULT(ioctl, params, message) \
    CHECK_SUCCESS(_RUN_IOCTL(ioctl, #ioctl, params), message)


static anet_accel_dma_buffer_type driver_dma_buffer_type_to_dma_buffer_type(AnetAccelRTDriver::DmaBufferType buffer_type) {
    switch (buffer_type) {
    case AnetAccelRTDriver::DmaBufferType::USER_PTR_BUFFER:
        return ANET_ACCEL_DMA_USER_PTR_BUFFER;
    case AnetAccelRTDriver::DmaBufferType::DMABUF_BUFFER:
        return ANET_ACCEL_DMA_DMABUF_BUFFER;
    }

    assert(false);
    return ANET_ACCEL_DMA_BUFFER_MAX_ENUM;
}

static anet_accel_dma_data_direction direction_to_dma_data_direction(AnetAccelRTDriver::DmaDirection direction) {
    switch (direction) {
    case AnetAccelRTDriver::DmaDirection::H2D:
        return ANET_ACCEL_DMA_TO_DEVICE;
    case AnetAccelRTDriver::DmaDirection::D2H:
        return ANET_ACCEL_DMA_FROM_DEVICE;
    case AnetAccelRTDriver::DmaDirection::BOTH:
        return ANET_ACCEL_DMA_BIDIRECTIONAL;
    }

    assert(false);
    // On release build Return value that will make ioctls to fail.
    return ANET_ACCEL_DMA_NONE;
}

static AnetAccelRTDriver::DeviceBoardType board_type_to_device_board_type(enum anet_accel_board_type board_type) {
    switch (board_type) {
    case ANET_ACCEL_BOARD_TYPE_ANET_ACCEL8:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_ANET_ACCEL8;
    case ANET_ACCEL_BOARD_TYPE_ANET_ACCEL15:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_ANET_ACCEL15;
    case ANET_ACCEL_BOARD_TYPE_ANET_ACCEL15L:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_ANET_ACCEL15L;
    case ANET_ACCEL_BOARD_TYPE_ANET_ACCEL10H:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_ANET_ACCEL10H;
    case ANET_ACCEL_BOARD_TYPE_ANET_ACCEL10H_LEGACY:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_ANET_ACCEL10H_LEGACY;
    case ANET_ACCEL_BOARD_TYPE_MARS:
        return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_MARS;
    default:
        LOGGER__ERROR("Invalid board type from ioctl {}", static_cast<int>(board_type));
        break;
    }

    assert(false);
    // On release build Return value that will make ioctls to fail.
    return AnetAccelRTDriver::DeviceBoardType::DEVICE_BOARD_TYPE_COUNT;
}

// TODO: validate wraparounds for buffer/mapping handles in the driver (HRT-9509)
const uintptr_t AnetAccelRTDriver::INVALID_DRIVER_BUFFER_HANDLE_VALUE = INVALID_DRIVER_HANDLE_VALUE;
const size_t AnetAccelRTDriver::INVALID_DRIVER_VDMA_MAPPING_HANDLE_VALUE = INVALID_DRIVER_HANDLE_VALUE;
const uint8_t AnetAccelRTDriver::INVALID_VDMA_CHANNEL_INDEX = INVALID_VDMA_CHANNEL;

#if defined(__linux__) || defined(_WIN32)
const vdma_mapped_buffer_driver_identifier AnetAccelRTDriver::INVALID_MAPPED_BUFFER_DRIVER_IDENTIFIER = INVALID_DRIVER_HANDLE_VALUE;
#elif __QNX__
const vdma_mapped_buffer_driver_identifier AnetAccelRTDriver::INVALID_MAPPED_BUFFER_DRIVER_IDENTIFIER = -1;
#else
#error "unsupported platform!"
#endif

Expected<std::unique_ptr<AnetAccelRTDriver>> AnetAccelRTDriver::create(const std::string &device_id, const std::string &dev_path)
{
    TRY(auto fd, open_device_file(dev_path));

    auto device_id_lower = StringUtils::to_lower(device_id);

    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    std::unique_ptr<AnetAccelRTDriver> driver(new (std::nothrow) AnetAccelRTDriver(device_id_lower, std::move(fd), status));
    CHECK_NOT_NULL_AS_EXPECTED(driver, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    CHECK_SUCCESS_AS_EXPECTED(status);

    return driver;
}

Expected<std::unique_ptr<AnetAccelRTDriver>> AnetAccelRTDriver::create_pcie(const std::string &device_id)
{
    TRY(const auto scan_results, scan_devices());

    auto device_found = std::find_if(scan_results.cbegin(), scan_results.cend(),
        [device_id=StringUtils::to_lower(device_id)](const auto &compared_scan_result) {
            return (device_id == compared_scan_result.device_id);
        });
    CHECK(device_found != scan_results.cend(), ANET_ACCEL_INVALID_ARGUMENT, "Requested device not found");

    return create(device_found->device_id, device_found->dev_path);
}

Expected<std::unique_ptr<AnetAccelRTDriver>> AnetAccelRTDriver::create_integrated_nnc()
{
    return create(INTEGRATED_NNC_DEVICE_ID, INTEGRATED_NNC_DRIVER_PATH);
}

bool AnetAccelRTDriver::is_integrated_nnc_loaded()
{
#if defined(_MSC_VER)
    // windows is not supported for integrated_nnc driver
    return false;
#else
    return (access(INTEGRATED_NNC_DRIVER_PATH.c_str(), F_OK) == 0);
#endif // defined(_MSC_VER)
}

Expected<std::unique_ptr<AnetAccelRTDriver>> AnetAccelRTDriver::create_pcie_ep()
{
    return create(PCIE_EP_DEVICE_ID, PCIE_EP_DRIVER_PATH);
}

bool AnetAccelRTDriver::is_pcie_ep_loaded()
{
#if defined(_MSC_VER)
    // windows is not supported for pcie_ep driver
    return false;
#else
    return (access(PCIE_EP_DRIVER_PATH.c_str(), F_OK) == 0);
#endif // defined(_MSC_VER)
}

static anet_accel_status validate_driver_version(const anet_accel_driver_info &driver_info)
{
    anet_accel_version_t library_version{};
    auto status = anet_accel_get_library_version(&library_version);
    CHECK_SUCCESS(status);
    CHECK((driver_info.major_version == library_version.major) &&
        (driver_info.minor_version == library_version.minor) &&
        (driver_info.revision_version == library_version.revision), ANET_ACCEL_INVALID_DRIVER_VERSION,
        "Driver version ({}.{}.{}) is different from library version ({}.{}.{})",
        driver_info.major_version, driver_info.minor_version, driver_info.revision_version,
        library_version.major, library_version.minor, library_version.revision);
    return ANET_ACCEL_SUCCESS;
}

AnetAccelRTDriver::AnetAccelRTDriver(const std::string &device_id, FileDescriptor &&fd, anet_accel_status &status) :
    m_fd(std::move(fd)),
    m_device_id(device_id),
    m_allocate_driver_buffer(false)
{
    anet_accel_driver_info driver_info{};
    status = RUN_IOCTL(ANET_ACCEL_QUERY_DRIVER_INFO, &driver_info);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Failed to query driver info with {}", status);
        return;
    }
    status = validate_driver_version(driver_info);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Driver version mismatch, status {}", status);
        return;
    }

    anet_accel_device_properties device_properties{};
    status = RUN_IOCTL(ANET_ACCEL_QUERY_DEVICE_PROPERTIES, &device_properties);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Failed query pcie device properties with {}", status);
        return;
    }

    m_desc_max_page_size = device_properties.desc_max_page_size;
    m_allocate_driver_buffer = (ANET_ACCEL_ALLOCATION_MODE_DRIVER == device_properties.allocation_mode);
    m_dma_engines_count = device_properties.dma_engines_count;
    m_board_type = board_type_to_device_board_type(device_properties.board_type);
    if (DeviceBoardType::DEVICE_BOARD_TYPE_COUNT == m_board_type) {
        LOGGER__ERROR("Invalid board type returned from ioctl {}", static_cast<int>(device_properties.board_type));
        status = ANET_ACCEL_DRIVER_INVALID_RESPONSE;
        return;
    }

    switch (device_properties.dma_type) {
    case ANET_ACCEL_DMA_TYPE_PCIE:
        m_dma_type = DmaType::PCIE;
        break;
    case ANET_ACCEL_DMA_TYPE_DRAM:
        m_dma_type = DmaType::DRAM;
        break;
    case ANET_ACCEL_DMA_TYPE_PCI_EP:
        m_dma_type = DmaType::PCIE_EP;
        break;
    default:
        LOGGER__ERROR("Invalid dma type returned from ioctl {}", static_cast<int>(device_properties.dma_type));
        status = ANET_ACCEL_DRIVER_INVALID_RESPONSE;
        return;
    }

    m_is_fw_loaded = device_properties.is_fw_loaded;

#ifdef __QNX__
    m_resource_manager_pid = device_properties.resource_manager_pid;
#endif // __QNX__

    status = ANET_ACCEL_SUCCESS;
}

AnetAccelRTDriver::~AnetAccelRTDriver()
{
    for (const auto &buffer_info : m_mapped_buffer) {
        auto status = vdma_buffer_unmap_ioctl(buffer_info.second.handle);
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__ERROR("Failed to unmap buffer handle {} status {}", buffer_info.second.handle, status);
        }
    }
}

Expected<std::vector<AnetAccelRTDriver::DeviceInfo>> scan_all_devices()
{
    std::vector<AnetAccelRTDriver::DeviceInfo> devices_info;

    TRY(auto nnc_devices, scan_nnc_devices());
    if (!nnc_devices.empty()) {
        devices_info.insert(devices_info.end(), nnc_devices.begin(), nnc_devices.end());
    }

    TRY(auto soc_devices, scan_soc_devices());
    if (!soc_devices.empty()) {
        devices_info.insert(devices_info.end(), soc_devices.begin(), soc_devices.end());
    }

    return devices_info;
}

Expected<std::vector<AnetAccelRTDriver::DeviceInfo>> AnetAccelRTDriver::scan_devices()
{
    return scan_all_devices();
}

Expected<std::vector<AnetAccelRTDriver::DeviceInfo>> AnetAccelRTDriver::scan_devices(AcceleratorType acc_type)
{
    std::vector<AnetAccelRTDriver::DeviceInfo> devices_info;

    if (AcceleratorType::SOC_ACCELERATOR == acc_type) {
        TRY(devices_info, scan_soc_devices());
    } else if (AcceleratorType::NNC_ACCELERATOR == acc_type) {
        TRY(devices_info, scan_nnc_devices());
    }

    return devices_info;
}

anet_accel_status AnetAccelRTDriver::read_memory(MemoryType memory_type, uint64_t address, void *buf, size_t size)
{
    (void)memory_type;
    (void)address;
    (void)buf;
    (void)size;
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status AnetAccelRTDriver::write_memory(MemoryType memory_type, uint64_t address, const void *buf, size_t size)
{
    (void)memory_type;
    (void)address;
    (void)buf;
    (void)size;
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status AnetAccelRTDriver::vdma_enable_channels(const ChannelsBitmap &channels_bitmap, bool enable_timestamps_measure)
{
    CHECK(is_valid_channels_bitmap(channels_bitmap), ANET_ACCEL_INVALID_ARGUMENT, "Invalid channel bitmap given");
    anet_accel_vdma_enable_channels_params params{};
    std::copy(channels_bitmap.begin(), channels_bitmap.end(), params.channels_bitmap_per_engine);
    params.enable_timestamps_measure = enable_timestamps_measure;

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_ENABLE_CHANNELS, &params, "Failed to enable vdma channels");
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::vdma_disable_channels(const ChannelsBitmap &channels_bitmap)
{
    CHECK(is_valid_channels_bitmap(channels_bitmap), ANET_ACCEL_INVALID_ARGUMENT, "Invalid channel bitmap given");
    anet_accel_vdma_disable_channels_params params{};
    std::copy(channels_bitmap.begin(), channels_bitmap.end(), params.channels_bitmap_per_engine);

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_DISABLE_CHANNELS, &params, "Failed to disable vdma channels");
    return ANET_ACCEL_SUCCESS;
}

static Expected<ChannelInterruptTimestampList> create_interrupt_timestamp_list(
    anet_accel_vdma_interrupts_read_timestamp_params &inter_data)
{
    CHECK_AS_EXPECTED(inter_data.timestamps_count <= MAX_IRQ_TIMESTAMPS_SIZE, ANET_ACCEL_DRIVER_INVALID_RESPONSE,
        "Invalid channel interrupts timestamps count returned {}", inter_data.timestamps_count);
    ChannelInterruptTimestampList timestamp_list{};

    timestamp_list.count = inter_data.timestamps_count;
    for (size_t i = 0; i < timestamp_list.count; i++) {
        timestamp_list.timestamp_list[i].timestamp = std::chrono::nanoseconds(inter_data.timestamps[i].timestamp_ns);
        timestamp_list.timestamp_list[i].desc_num_processed = inter_data.timestamps[i].desc_num_processed;
    }
    return timestamp_list;
}

static Expected<IrqData> to_irq_data(const anet_accel_vdma_interrupts_wait_params& params,
    uint8_t engines_count)
{
    static_assert(ARRAY_ENTRIES(IrqData::channels_irq_data) == ARRAY_ENTRIES(params.irq_data), "Mismatch irq data size");
    CHECK_AS_EXPECTED(params.channels_count <= ARRAY_ENTRIES(params.irq_data), ANET_ACCEL_DRIVER_INVALID_RESPONSE,
        "Invalid channels count returned from vdma_interrupts_wait");

    IrqData irq{};
    irq.channels_count = params.channels_count;
    for (uint8_t i = 0; i < params.channels_count; i++) {
        const auto engine_index = params.irq_data[i].engine_index;
        const auto channel_index = params.irq_data[i].channel_index;
        CHECK_AS_EXPECTED(engine_index < engines_count, ANET_ACCEL_DRIVER_INVALID_RESPONSE,
            "Invalid engine index {} returned from vdma_interrupts_wait, max {}", engine_index, engines_count);
        CHECK_AS_EXPECTED(channel_index < MAX_VDMA_CHANNELS_PER_ENGINE, ANET_ACCEL_DRIVER_INVALID_RESPONSE,
            "Invalid channel_index index {} returned from vdma_interrupts_wait", channel_index);

        irq.channels_irq_data[i].channel_id.engine_index = engine_index;
        irq.channels_irq_data[i].channel_id.channel_index = channel_index;
        irq.channels_irq_data[i].validation_success = true;
        irq.channels_irq_data[i].is_active = true;

        if (params.irq_data[i].data == ANET_ACCEL_VDMA_TRANSFER_DATA_CHANNEL_WITH_ERROR) {
            irq.channels_irq_data[i].validation_success = false;
        } else if (params.irq_data[i].data == ANET_ACCEL_VDMA_TRANSFER_DATA_CHANNEL_NOT_ACTIVE) {
            irq.channels_irq_data[i].is_active = false;
        } else {
            irq.channels_irq_data[i].transfers_completed = params.irq_data[i].data;
        }
    }
    return irq;
}

Expected<IrqData> AnetAccelRTDriver::vdma_interrupts_wait(const ChannelsBitmap &channels_bitmap)
{
    CHECK_AS_EXPECTED(is_valid_channels_bitmap(channels_bitmap), ANET_ACCEL_INVALID_ARGUMENT, "Invalid channel bitmap given");
    anet_accel_vdma_interrupts_wait_params params{};
    std::copy(channels_bitmap.begin(), channels_bitmap.end(), params.channels_bitmap_per_engine);

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_INTERRUPTS_WAIT, &params, "Failed wait vdma interrupts");

    return to_irq_data(params, static_cast<uint8_t>(m_dma_engines_count));
}

Expected<ChannelInterruptTimestampList> AnetAccelRTDriver::vdma_interrupts_read_timestamps(vdma::ChannelId channel_id)
{
    anet_accel_vdma_interrupts_read_timestamp_params params{};
    params.engine_index = channel_id.engine_index;
    params.channel_index = channel_id.channel_index;

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_INTERRUPTS_READ_TIMESTAMPS, &params, "Failed read vdma interrupts timestamps");

    return create_interrupt_timestamp_list(params);
}

Expected<std::vector<uint8_t>> AnetAccelRTDriver::read_notification()
{
    anet_accel_d2h_notification notification_buffer{};
    auto status = RUN_IOCTL(ANET_ACCEL_READ_NOTIFICATION, &notification_buffer);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__DEBUG("Failed read notification, {}", status);
        return make_unexpected(status);
    }

    std::vector<uint8_t> notification(notification_buffer.buffer_len);
    memcpy(notification.data(), notification_buffer.buffer, notification_buffer.buffer_len);
    return notification;
}

anet_accel_status AnetAccelRTDriver::disable_notifications()
{
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_DISABLE_NOTIFICATION, nullptr, "Failed disable notifications");
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::fw_control(const void *request, size_t request_len, void *response)
{
    CHECK_ARG_NOT_NULL(request);
    CHECK_ARG_NOT_NULL(response);

    anet_accel_fw_control command = {};
    command.request_len = static_cast<uint32_t>(request_len);
    CHECK(request_len <= sizeof(command.request), ANET_ACCEL_INVALID_ARGUMENT,
          "FW-Control request size too large: {}", request_len);

    memcpy(&command.request, request, request_len);

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_FW_CONTROL, &command, "Failed in fw_control");

    memcpy(response, &command.response, command.response_len);

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::read_log(uint8_t *buffer, size_t buffer_size, size_t *read_bytes, anet_accel_cpu_id_t cpu_id)
{
    CHECK_ARG_NOT_NULL(buffer);
    CHECK_ARG_NOT_NULL(read_bytes);

    anet_accel_read_log_params params{};
    params.is_app_cpu = (cpu_id == ANET_ACCEL_CPU_ID_0);
    params.buffer_size = buffer_size;
    params.read_bytes = 0;

    CHECK(buffer_size <= sizeof(params.buffer), ANET_ACCEL_DRIVER_INVALID_RESPONSE,
        "Given buffer size {} is bigger than buffer size used to read logs {}", buffer_size, sizeof(params.buffer));

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_READ_LOG, &params, "Failed to read fw log");

    CHECK(params.read_bytes <= sizeof(params.buffer), ANET_ACCEL_DRIVER_INVALID_RESPONSE,
        "Amount of bytes read from log {} is bigger than size of buffer {}", params.read_bytes, sizeof(params.buffer));

    memcpy(buffer, params.buffer, params.read_bytes);
    *read_bytes = params.read_bytes;

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::reset_nn_core()
{
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_RESET_NN_CORE, nullptr, "Failed reset nn_core");
    return ANET_ACCEL_SUCCESS;
}

Expected<uint64_t> AnetAccelRTDriver::write_action_list(uint8_t *data, size_t size)
{
    anet_accel_write_action_list_params params{};
    params.size = size;
    params.data = data;

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_WRITE_ACTION_LIST, &params, "Failed write action list");

    uint64_t dma_address = params.dma_address;
    return dma_address;
}

Expected<AnetAccelRTDriver::VdmaBufferHandle> AnetAccelRTDriver::vdma_buffer_map_dmabuf(int dmabuf_fd, size_t required_size,
    DmaDirection data_direction, DmaBufferType buffer_type)
{
    CHECK_AS_EXPECTED (DmaBufferType::DMABUF_BUFFER == buffer_type, ANET_ACCEL_INVALID_ARGUMENT,
        "Error, Invalid buffer type given, buffer type {}", static_cast<int>(buffer_type));

    return vdma_buffer_map(static_cast<uintptr_t>(dmabuf_fd), required_size, data_direction,
        INVALID_MAPPED_BUFFER_DRIVER_IDENTIFIER, buffer_type);
}

Expected<AnetAccelRTDriver::VdmaBufferHandle> AnetAccelRTDriver::vdma_buffer_map(uintptr_t user_address, size_t required_size,
    DmaDirection data_direction, const vdma_mapped_buffer_driver_identifier &driver_buff_handle,
    DmaBufferType buffer_type) {

    std::unique_lock<std::mutex> mapping_lock(m_mapped_buffer_lock);
    auto mapped_buffer_key = MappedBufferKey{user_address, data_direction, required_size};
    auto mapped_buffer = m_mapped_buffer.find(mapped_buffer_key);

    if (mapped_buffer != m_mapped_buffer.end()) {
        // Buffer already mapped, increase ref count and use it.
        assert(mapped_buffer->second.mapped_count > 0);
        const bool mismatched_driver_handle = (driver_buff_handle != INVALID_MAPPED_BUFFER_DRIVER_IDENTIFIER) &&
            (mapped_buffer->second.driver_buff_handle != driver_buff_handle);
        CHECK(!mismatched_driver_handle, ANET_ACCEL_INVALID_ARGUMENT,
            "Mapped buffer driver handle 0x{:x} is different than required handle 0x{:x}", mapped_buffer->second.driver_buff_handle,
            driver_buff_handle);

        mapped_buffer->second.mapped_count++;
        return Expected<VdmaBufferHandle>(mapped_buffer->second.handle);
    } else {
        // Buffer not mapped, map it now
        auto handle = vdma_buffer_map_ioctl(user_address, required_size, data_direction,
            driver_buff_handle, buffer_type);
        CHECK_EXPECTED(handle);

        const auto mapping_count = 1;
        m_mapped_buffer[mapped_buffer_key] = MappedBufferInfo {
            handle.value(),
            driver_buff_handle,
            mapping_count
        };

        return handle.release();
    }
}

anet_accel_status AnetAccelRTDriver::vdma_buffer_unmap(uintptr_t user_address, size_t size, DmaDirection data_direction)
{
    std::unique_lock<std::mutex> mapping_lock(m_mapped_buffer_lock);
    auto mapped_buffer_key = MappedBufferKey{user_address, data_direction, size};
    auto mapped_buffer = m_mapped_buffer.find(mapped_buffer_key);
    CHECK(mapped_buffer != m_mapped_buffer.end(), ANET_ACCEL_NOT_FOUND, "Mapped buffer {} {} not found",
        user_address, size);

    assert(mapped_buffer->second.mapped_count > 0);
    mapped_buffer->second.mapped_count--;
    if (mapped_buffer->second.mapped_count == 0) {
        const auto handle = mapped_buffer->second.handle;
        m_mapped_buffer.erase(mapped_buffer_key);
        return vdma_buffer_unmap_ioctl(handle);
    }
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::vdma_buffer_sync(VdmaBufferHandle handle, DmaSyncDirection sync_direction,
    size_t offset, size_t count)
{
#ifndef __QNX__
    anet_accel_vdma_buffer_sync_params sync_info{};
    sync_info.handle = handle;
    sync_info.sync_type = (sync_direction == DmaSyncDirection::TO_HOST) ? ANET_ACCEL_SYNC_FOR_CPU : ANET_ACCEL_SYNC_FOR_DEVICE;
    sync_info.offset = offset;
    sync_info.count = count;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_BUFFER_SYNC, &sync_info, "Failed sync vdma buffer");
    return ANET_ACCEL_SUCCESS;
// TODO: HRT-6717 - Remove ifdef when Implement sync ioctl (if determined needed in qnx)
#else /*  __QNX__ */
    (void) handle;
    (void) sync_direction;
    (void) offset;
    (void) count;
    return ANET_ACCEL_SUCCESS;
#endif
}

anet_accel_status AnetAccelRTDriver::descriptors_list_program(uintptr_t desc_handle, VdmaBufferHandle buffer_handle,
    size_t buffer_size, size_t buffer_offset, uint8_t channel_index, uint32_t starting_desc, uint32_t batch_size,
    bool should_bind, InterruptsDomain last_desc_interrupts, uint32_t stride)
{
    anet_accel_desc_list_program_params params{};
    params.buffer_handle = buffer_handle;
    params.buffer_size = buffer_size;
    params.buffer_offset = buffer_offset;
    params.batch_size = batch_size;
    params.desc_handle = desc_handle;
    params.channel_index = channel_index;
    params.starting_desc = starting_desc;

    params.should_bind = should_bind;
    params.last_interrupts_domain = (anet_accel_vdma_interrupts_domain)last_desc_interrupts;
    params.stride = stride;

#ifdef NDEBUG
    params.is_debug = false;
#else
    params.is_debug = true;
#endif

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_DESC_LIST_PROGRAM, &params, "Failed bind buffer to desc list");
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status AnetAccelRTDriver::launch_transfer(vdma::ChannelId channel_id, uintptr_t desc_handle,
    uint32_t starting_desc, const std::vector<TransferBuffer> &transfer_buffers,
    bool should_bind, InterruptsDomain first_desc_interrupts, InterruptsDomain last_desc_interrupts)
{
    CHECK(is_valid_channel_id(channel_id), ANET_ACCEL_INVALID_ARGUMENT, "Invalid channel id {} given", channel_id);
    CHECK(transfer_buffers.size() <= ARRAY_ENTRIES(anet_accel_vdma_launch_transfer_params::buffers), ANET_ACCEL_INVALID_ARGUMENT,
        "Invalid transfer buffers size {} given", transfer_buffers.size());

    anet_accel_vdma_launch_transfer_params params{};
    params.engine_index = channel_id.engine_index;
    params.channel_index = channel_id.channel_index;
    params.desc_handle = desc_handle;
    params.starting_desc = starting_desc;
    params.buffers_count = static_cast<uint8_t>(transfer_buffers.size());
    for (size_t i = 0; i < transfer_buffers.size(); i++) {
        params.buffers[i].buffer_type = transfer_buffers[i].is_dma_buf ? 
            ANET_ACCEL_DMA_DMABUF_BUFFER : ANET_ACCEL_DMA_USER_PTR_BUFFER;
        params.buffers[i].addr_or_fd = transfer_buffers[i].addr_or_fd;
        params.buffers[i].size = static_cast<uint32_t>(transfer_buffers[i].size);
    }
    params.should_bind = should_bind;
    params.first_interrupts_domain = (anet_accel_vdma_interrupts_domain)first_desc_interrupts;
    params.last_interrupts_domain = (anet_accel_vdma_interrupts_domain)last_desc_interrupts;

#ifdef NDEBUG
    params.is_debug = false;
#else
    params.is_debug = true;
#endif

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_LAUNCH_TRANSFER, &params, "Failed launch transfer");

    return ANET_ACCEL_SUCCESS;
}

#if defined(__linux__)
Expected<uintptr_t> AnetAccelRTDriver::vdma_low_memory_buffer_alloc(size_t size)
{
    anet_accel_allocate_low_memory_buffer_params params{};
    params.buffer_size = size;
    params.buffer_handle = 0;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_LOW_MEMORY_BUFFER_ALLOC, &params, "Failed to allocate buffer");

    return std::move(params.buffer_handle);
}

anet_accel_status AnetAccelRTDriver::vdma_low_memory_buffer_free(uintptr_t buffer_handle)
{
    anet_accel_free_low_memory_buffer_params params{};
    params.buffer_handle = buffer_handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_LOW_MEMORY_BUFFER_FREE, &params, "Failed to free allocated buffer");
    return ANET_ACCEL_SUCCESS;
}

Expected<ContinousBufferInfo> AnetAccelRTDriver::vdma_continuous_buffer_alloc(size_t size)
{
    auto handle_to_dma_address_pair = continous_buffer_alloc_ioctl(size);
    if (!handle_to_dma_address_pair) {
        // Log in continous_buffer_alloc_ioctl
        return make_unexpected(handle_to_dma_address_pair.status());
    }

    const auto desc_handle = handle_to_dma_address_pair->first;
    const auto dma_address = handle_to_dma_address_pair->second;

    auto user_address = continous_buffer_mmap(desc_handle, size);
    if (!user_address) {
        auto status = continous_buffer_free_ioctl(desc_handle);
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__ERROR("Failed releasing conitnous buffer, status {}", status);
            // continue
        }
        return make_unexpected(user_address.status());
    }

    return ContinousBufferInfo{desc_handle, dma_address, size, user_address.release()};
}

anet_accel_status AnetAccelRTDriver::vdma_continuous_buffer_free(const ContinousBufferInfo &buffer_info)
{
    anet_accel_status status = ANET_ACCEL_SUCCESS;

    auto unmap_status = continous_buffer_munmap(buffer_info.user_address, buffer_info.size);
    if (ANET_ACCEL_SUCCESS != unmap_status) {
        LOGGER__ERROR("Continous buffer list unmap failed with {}", unmap_status);
        status = unmap_status;
        // continue
    }

    auto release_status = continous_buffer_free_ioctl(buffer_info.handle);
    if (ANET_ACCEL_SUCCESS != release_status) {
        LOGGER__ERROR("Continous buffer release status failed with {}", release_status);
        status = release_status;
        // continue
    }

    return status;
}
#elif defined(__QNX__) || defined(_WIN32)

Expected<uintptr_t> AnetAccelRTDriver::vdma_low_memory_buffer_alloc(size_t /* size */)
{
    LOGGER__ERROR("Low memory buffer not supported for platform");
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

anet_accel_status AnetAccelRTDriver::vdma_low_memory_buffer_free(uintptr_t /* buffer_handle */)
{
    LOGGER__ERROR("Low memory buffer not supported for platform");
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

Expected<ContinousBufferInfo> AnetAccelRTDriver::vdma_continuous_buffer_alloc(size_t /* size */)
{
    LOGGER__ERROR("Continous buffer not supported for platform");
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

anet_accel_status AnetAccelRTDriver::vdma_continuous_buffer_free(const ContinousBufferInfo &/* buffer_info */)
{
    LOGGER__ERROR("Continous buffer not supported for platform");
    return ANET_ACCEL_NOT_SUPPORTED;
}

#else
#error "unsupported platform!"
#endif

anet_accel_status AnetAccelRTDriver::mark_as_used()
{
    anet_accel_mark_as_in_use_params params{};
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_MARK_AS_IN_USE, &params, "Failed mark as used");
    return params.in_use ? ANET_ACCEL_DEVICE_IN_USE : ANET_ACCEL_SUCCESS;
}

Expected<std::pair<vdma::ChannelId, vdma::ChannelId>> AnetAccelRTDriver::soc_connect(uint16_t port_number,
    uintptr_t input_buffer_desc_handle, uintptr_t output_buffer_desc_handle)
{
    anet_accel_soc_connect_params params{};
    params.port_number = port_number;
    params.input_desc_handle = input_buffer_desc_handle;
    params.output_desc_handle = output_buffer_desc_handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_SOC_CONNECT, &params, "Failed soc_connect");
    vdma::ChannelId input_channel{0, params.input_channel_index};
    vdma::ChannelId output_channel{0, params.output_channel_index};
    return std::make_pair(input_channel, output_channel);
}

Expected<std::pair<vdma::ChannelId, vdma::ChannelId>> AnetAccelRTDriver::pci_ep_accept(uint16_t port_number,
    uintptr_t input_buffer_desc_handle, uintptr_t output_buffer_desc_handle)
{
    anet_accel_pci_ep_accept_params params{};
    params.port_number = port_number;
    params.input_desc_handle = input_buffer_desc_handle;
    params.output_desc_handle = output_buffer_desc_handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_PCI_EP_ACCEPT, &params, "Failed pci_ep accept");
    vdma::ChannelId input_channel{0, params.input_channel_index};
    vdma::ChannelId output_channel{0, params.output_channel_index};
    return std::make_pair(input_channel, output_channel);
}

anet_accel_status AnetAccelRTDriver::close_connection(vdma::ChannelId input_channel, vdma::ChannelId output_channel,
    PcieSessionType session_type)
{
    if (PcieSessionType::SERVER == session_type) {
        anet_accel_pci_ep_close_params params{};
        params.input_channel_index = input_channel.channel_index;
        params.output_channel_index = output_channel.channel_index;
        RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_PCI_EP_CLOSE, &params, "Failed pci_ep_close");
        return ANET_ACCEL_SUCCESS;
    } else if (PcieSessionType::CLIENT == session_type) {
        anet_accel_soc_close_params params{};
        params.input_channel_index = input_channel.channel_index;
        params.output_channel_index = output_channel.channel_index;
        RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_SOC_CLOSE, &params, "Failed soc_close");
        return ANET_ACCEL_SUCCESS;
    } else {
        LOGGER__ERROR("close_connection not supported with session type {}", static_cast<int>(session_type));
        return ANET_ACCEL_NOT_SUPPORTED;
    }
}

#if defined(__linux__)
static bool is_blocking_ioctl(unsigned long request)
{
    switch (request) {
    case ANET_ACCEL_VDMA_INTERRUPTS_WAIT:
    case ANET_ACCEL_FW_CONTROL:
    case ANET_ACCEL_READ_NOTIFICATION:
    case ANET_ACCEL_PCI_EP_ACCEPT:
        return true;
    default:
        return false;
    }
}

template<typename PointerType>
int AnetAccelRTDriver::run_ioctl(uint32_t ioctl_code, PointerType param)
{
    // We lock m_driver lock on all request but the blocking onces. Read m_driver_lock doc in the header
    std::unique_lock<std::mutex> lock;
    if (!is_blocking_ioctl(ioctl_code)) {
        lock = std::unique_lock<std::mutex>(m_driver_lock);
    }

    return run_anet_accel_ioctl(m_fd, ioctl_code, param);
}
#elif defined(__QNX__) || defined(_WIN32)

template<typename PointerType>
int AnetAccelRTDriver::run_ioctl(uint32_t ioctl_code, PointerType param)
{
    return run_anet_accel_ioctl(m_fd, ioctl_code, param);
}
#else
#error "Unsupported platform"
#endif





#if defined(__linux__) || defined(_WIN32)
Expected<AnetAccelRTDriver::VdmaBufferHandle> AnetAccelRTDriver::vdma_buffer_map_ioctl(uintptr_t user_address, size_t required_size,
    DmaDirection data_direction, const vdma_mapped_buffer_driver_identifier &driver_buff_handle,
    DmaBufferType buffer_type)
{
    anet_accel_vdma_buffer_map_params map_user_buffer_info{};
    map_user_buffer_info.user_address = user_address;
    map_user_buffer_info.size = required_size;
    map_user_buffer_info.data_direction = direction_to_dma_data_direction(data_direction);
    map_user_buffer_info.buffer_type = driver_dma_buffer_type_to_dma_buffer_type(buffer_type);
    map_user_buffer_info.allocated_buffer_handle = driver_buff_handle;
    map_user_buffer_info.mapped_handle = 0;

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_BUFFER_MAP, &map_user_buffer_info, "Failed map vdma buffer, please make sure using compatible api(dma buffer or raw buffer)");

    return std::move(map_user_buffer_info.mapped_handle);
}
#elif defined(__QNX__)
Expected<AnetAccelRTDriver::VdmaBufferHandle> AnetAccelRTDriver::vdma_buffer_map_ioctl(uintptr_t user_address, size_t required_size,
    DmaDirection data_direction, const vdma_mapped_buffer_driver_identifier &driver_buff_handle,
    DmaBufferType buffer_type)
{
    // Mapping is done by the driver_buff_handle (shm file descriptor), and not by address.
    (void)user_address;
    CHECK(driver_buff_handle != INVALID_MAPPED_BUFFER_DRIVER_IDENTIFIER, ANET_ACCEL_NOT_SUPPORTED,
        "On QNX only shared-memory buffers are allowed to be mapped");

    // Create shared memory handle to send to driver
    shm_handle_t shm_handle;
    int err = shm_create_handle(driver_buff_handle, m_resource_manager_pid, O_RDWR,
        &shm_handle, 0);
    if (0 != err) {
        LOGGER__ERROR("Error creating shm object handle, errno is: {}", errno);
        return make_unexpected(ANET_ACCEL_INTERNAL_FAILURE);
    }

    anet_accel_vdma_buffer_map_params map_user_buffer_info {
        .shared_memory_handle = shm_handle,
        .size = required_size,
        .data_direction = direction_to_dma_data_direction(data_direction),
        .buffer_type = driver_dma_buffer_type_to_dma_buffer_type(buffer_type),
        .allocated_buffer_handle = INVALID_DRIVER_HANDLE_VALUE,
        .mapped_handle = 0
    };

    // Note: The driver will accept the shm_handle, and will mmap it to its own address space. After the driver maps the
    // the shm, calling shm_delete_handle is not needed (but can't harm on the otherhand).
    // If the ioctl fails, we can't tell if the shm was mapped or not, so we delete it ourself.
    auto status = RUN_IOCTL(ANET_ACCEL_VDMA_BUFFER_MAP, &map_user_buffer_info);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Failed to map user buffer with {}", status);
        shm_delete_handle(shm_handle);
        return make_unexpected(status);
    }

    return VdmaBufferHandle(map_user_buffer_info.mapped_handle);
}
#else
#error "unsupported platform!"
#endif // __linux__

anet_accel_status AnetAccelRTDriver::vdma_buffer_unmap_ioctl(VdmaBufferHandle handle)
{
    anet_accel_vdma_buffer_unmap_params unmap_user_buffer_info{};
    unmap_user_buffer_info.mapped_handle = handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_BUFFER_UNMAP, &unmap_user_buffer_info, "Failed unmap vdma buffer");
    return ANET_ACCEL_SUCCESS;
}

Expected<desc_list_handle_t> AnetAccelRTDriver::descriptors_list_create(size_t desc_count,
    uint16_t desc_page_size, bool is_circular)
{
    CHECK(is_powerof2(desc_page_size), ANET_ACCEL_INVALID_ARGUMENT, "Invalid desc page size {}", desc_page_size);

    anet_accel_desc_list_create_params create_desc_info{};
    create_desc_info.desc_count = desc_count;
    create_desc_info.desc_page_size = desc_page_size;
    create_desc_info.is_circular = is_circular;

    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_DESC_LIST_CREATE, &create_desc_info, "Failed to create desc list");

    return Expected<desc_list_handle_t>(create_desc_info.desc_handle);
}

anet_accel_status AnetAccelRTDriver::descriptors_list_release(desc_list_handle_t handle)
{
    struct anet_accel_desc_list_release_params params{};
    params.desc_handle = handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_DESC_LIST_RELEASE, &params, "Failed release desc list");
    return ANET_ACCEL_SUCCESS;
}

#if defined(__linux__)

Expected<std::pair<uintptr_t, uint64_t>> AnetAccelRTDriver::continous_buffer_alloc_ioctl(size_t size)
{
    anet_accel_allocate_continuous_buffer_params params{};
    params.buffer_size = size;
    params.buffer_handle = 0;
    params.dma_address = 0;

    auto status = RUN_IOCTL(ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_ALLOC, &params);
    if (ANET_ACCEL_OUT_OF_HOST_CMA_MEMORY == status) {
        LOGGER__INFO("Out of CMA memory for continous buffer, size {}", size);
        return make_unexpected(status);
    } else {
        CHECK_SUCCESS(status, "Failed to allocate continous buffer, size {}", size);
    }

    return std::make_pair(params.buffer_handle, params.dma_address);
}

anet_accel_status AnetAccelRTDriver::continous_buffer_free_ioctl(uintptr_t buffer_handle)
{
    anet_accel_free_continuous_buffer_params params{};
    params.buffer_handle = buffer_handle;
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_FREE, &params, "Failed free continuous buffer");
    return ANET_ACCEL_SUCCESS;
}

Expected<void *> AnetAccelRTDriver::continous_buffer_mmap(uintptr_t desc_handle, size_t size)
{
    // We lock m_driver_lock before calling mmap. Read m_driver_lock doc in the header
    std::unique_lock<std::mutex> lock(m_driver_lock);

    void *address = mmap(nullptr, size, PROT_WRITE | PROT_READ, MAP_SHARED, m_fd, (off_t)desc_handle);
    if (MAP_FAILED == address) {
        LOGGER__ERROR("Failed to continous buffer buffer with errno: {}", errno);
        return make_unexpected(ANET_ACCEL_DRIVER_OPERATION_FAILED);
    }
    return address;
}

anet_accel_status AnetAccelRTDriver::continous_buffer_munmap(void *address, size_t size)
{
    if (0 != munmap(address, size)) {
        LOGGER__ERROR("munmap of address {}, length: {} failed with errno: {}", address, size, errno);
        return ANET_ACCEL_DRIVER_OPERATION_FAILED;
    }
    return ANET_ACCEL_SUCCESS;
}

#endif

bool AnetAccelRTDriver::is_valid_channel_id(const vdma::ChannelId &channel_id)
{
    return (channel_id.engine_index < m_dma_engines_count) && (channel_id.channel_index < MAX_VDMA_CHANNELS_PER_ENGINE);
}

anet_accel_status AnetAccelRTDriver::reset_chip()
{
    RUN_AND_CHECK_IOCTL_RESULT(ANET_ACCEL_SOC_POWER_OFF, nullptr, "Failed poweroff");
    return ANET_ACCEL_SUCCESS;
}
} /* namespace anet_accel_rt */
