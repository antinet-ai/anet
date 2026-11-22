/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file stream_internal.cpp
 * @brief Implementation of InputStreamBase and OutputStreamBase
 **/

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/transform.hpp"

#include "common/utils.hpp"
#include "common/logger_macros.hpp"
#include "common/os_utils.hpp"

#include "utils/buffer_storage.hpp"

#include "stream_common/stream_internal.hpp"


namespace anet_accel_rt
{

anet_accel_status InputStreamBase::write(const MemoryView &buffer)
{
    CHECK(buffer.size() == get_frame_size(), ANET_ACCEL_INVALID_ARGUMENT,
        "write size {} must be {}", buffer.size(), get_frame_size());

    CHECK(((buffer.size() % AnetAccelRTCommon::HW_DATA_ALIGNMENT) == 0), ANET_ACCEL_INVALID_ARGUMENT,
        "Input must be aligned to {} (got {})", AnetAccelRTCommon::HW_DATA_ALIGNMENT, buffer.size());

    return write_impl(buffer);
}

anet_accel_status InputStreamBase::write(const void *buffer, size_t size)
{
    return write(MemoryView::create_const(buffer, size));
}

anet_accel_status InputStreamBase::write_async(const MemoryView &buffer, const TransferDoneCallback &user_callback)
{
    CHECK(!buffer.empty(), ANET_ACCEL_INVALID_ARGUMENT, "Invalid buffer was passed to write_async");
    CHECK(0 == (reinterpret_cast<size_t>(buffer.data()) % AnetAccelRTCommon::HW_DATA_ALIGNMENT), ANET_ACCEL_INVALID_ARGUMENT,
        "User address must be aligned to {}", AnetAccelRTCommon::HW_DATA_ALIGNMENT);
    CHECK(buffer.size() == get_frame_size(), ANET_ACCEL_INVALID_ARGUMENT, "Write size {} must be frame size {}",
        buffer.size(), get_frame_size());

    auto wrapped_callback = [buffer, user_callback](anet_accel_status status) {
        user_callback(CompletionInfo(status, buffer.data(), buffer.size()));
    };
    return write_async(TransferRequest(buffer, wrapped_callback));
}

anet_accel_status InputStreamBase::write_async(const void *buffer, size_t size, const TransferDoneCallback &user_callback)
{
    return write_async(MemoryView::create_const(buffer, size), user_callback);
}

anet_accel_status InputStreamBase::write_async(int dmabuf_fd, size_t size, const TransferDoneCallback &user_callback)
{
    CHECK(0 != size, ANET_ACCEL_INVALID_ARGUMENT, "Invalid size was passed to write_async");

    auto wrapped_callback = [dmabuf_fd, size, user_callback](anet_accel_status status) {
        user_callback(CompletionInfo(status, dmabuf_fd, size));
    };
    return write_async(TransferRequest(anet_accel_dma_buffer_t{dmabuf_fd, size}, wrapped_callback));
}

anet_accel_status InputStreamBase::write_async(TransferRequest &&)
{
    LOGGER__ERROR("write_async not implemented for sync API");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status InputStreamBase::prepare_transfer(TransferRequest &&)
{
    LOGGER__ERROR("prepare_transfer  not implemented for sync API");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status InputStreamBase::cancel_prepared_transfers()
{
    LOGGER__ERROR("cancel_prepared_transfers not implemented for this type of stream");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status InputStreamBase::abort()
{
    LOGGER__ERROR("InputStream::abort is deprecated. One should use ConfiguredNetworkGroup::shutdown()");
    return abort_impl();
}

anet_accel_status InputStreamBase::clear_abort()
{
    LOGGER__ERROR("InputStream::clear_abort() is deprecated. To reuse network after shutdown, reconfigure it");
    return clear_abort_impl();
}

EventPtr &InputStreamBase::get_core_op_activated_event()
{
    return m_core_op_activated_event;
}

bool InputStreamBase::is_scheduled()
{
    return false;
}

// TODO - HRT-11739 - remove vdevice related members/functions (get/set_vdevice_core_op_handle)
void InputStreamBase::set_vdevice_core_op_handle(vdevice_core_op_handle_t /*core_op_handle*/) {}

anet_accel_status InputStreamBase::cancel_pending_transfers()
{
    LOGGER__ERROR("cancel_pending_transfers not implemented for this type of stream");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

OutputStreamBase::OutputStreamBase(const LayerInfo &layer_info, const anet_accel_stream_info_t &stream_info,
        const EventPtr &core_op_activated_event) :
    m_layer_info(layer_info), m_core_op_activated_event(core_op_activated_event)
{
    m_stream_info = stream_info;
    m_quant_infos = m_layer_info.quant_infos;
}

anet_accel_status OutputStreamBase::read(MemoryView buffer)
{
    CHECK(buffer.size() == get_frame_size(), ANET_ACCEL_INVALID_ARGUMENT, "Read size {} must be {}", buffer.size(),
        get_frame_size());

    return read_impl(buffer);
}

anet_accel_status OutputStreamBase::read(void *buffer, size_t size)
{
    return read(MemoryView(buffer, size));
}

anet_accel_status OutputStreamBase::read_async(MemoryView buffer, const TransferDoneCallback &user_callback)
{
    CHECK_ARG_NOT_NULL(buffer.data());
    CHECK(buffer.size() == get_frame_size(), ANET_ACCEL_INVALID_ARGUMENT, "Read size {} must be frame size {}", buffer.size(),
        get_frame_size());

    CHECK(!buffer.empty(), ANET_ACCEL_INVALID_ARGUMENT, "Invalid buffer was passed to read_async");
    CHECK(0 == (reinterpret_cast<size_t>(buffer.data()) % AnetAccelRTCommon::HW_DATA_ALIGNMENT), ANET_ACCEL_INVALID_ARGUMENT,
        "User address must be aligned to {}", AnetAccelRTCommon::HW_DATA_ALIGNMENT);
    CHECK(buffer.size() == get_frame_size(), ANET_ACCEL_INVALID_ARGUMENT, "Read size {} must be frame size {}",
        buffer.size(), get_frame_size());

    auto wrapped_callback = [buffer, user_callback](anet_accel_status status) {
        user_callback(CompletionInfo(status, const_cast<uint8_t*>(buffer.data()), buffer.size()));
    };
    return read_async(TransferRequest(buffer, wrapped_callback));
}

anet_accel_status OutputStreamBase::read_async(void *buffer, size_t size, const TransferDoneCallback &user_callback)
{
    return read_async(MemoryView(buffer, size), user_callback);
}

anet_accel_status OutputStreamBase::read_async(int dmabuf_fd, size_t size, const TransferDoneCallback &user_callback)
{
    CHECK(0 != size, ANET_ACCEL_INVALID_ARGUMENT, "Invalid size was passed to read_async");

    auto wrapped_callback = [dmabuf_fd, size, user_callback](anet_accel_status status) {
        user_callback(CompletionInfo(status, dmabuf_fd, size));
    };
    return read_async(TransferRequest(anet_accel_dma_buffer_t{dmabuf_fd, size}, wrapped_callback));
}

anet_accel_status OutputStreamBase::prepare_transfer(TransferRequest &&)
{
    LOGGER__ERROR("prepare_transfer not implemented for sync API");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status OutputStreamBase::cancel_prepared_transfers()
{
    LOGGER__ERROR("cancel_prepared_transfers not implemented for this type of stream");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status OutputStreamBase::read_unaligned_address_async(const MemoryView &, const TransferDoneCallback &)
{
    LOGGER__ERROR("read_unaligned_address_async not implemented OutputStreamBase");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status OutputStreamBase::read_async(TransferRequest &&)
{
    LOGGER__ERROR("read_async not implemented for sync API");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status OutputStreamBase::abort()
{
    LOGGER__ERROR("OutputStream::abort is deprecated. One should use ConfiguredNetworkGroup::shutdown()");
    return abort_impl();
}

anet_accel_status OutputStreamBase::clear_abort()
{
    LOGGER__ERROR("OutputStream::clear_abort() is deprecated. To reuse network after shutdown, reconfigure it");
    return clear_abort_impl();
}

EventPtr &OutputStreamBase::get_core_op_activated_event()
{
    return m_core_op_activated_event;
}

bool OutputStreamBase::is_scheduled()
{
    return false;
}

// TODO - HRT-11739 - remove vdevice related members/functions (get/set_vdevice_core_op_handle)
void OutputStreamBase::set_vdevice_core_op_handle(vdevice_core_op_handle_t) {}

anet_accel_status OutputStreamBase::cancel_pending_transfers()
{
    LOGGER__ERROR("cancel_pending_transfers not implemented for this type of stream");
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

} /* namespace anet_accel_rt */
