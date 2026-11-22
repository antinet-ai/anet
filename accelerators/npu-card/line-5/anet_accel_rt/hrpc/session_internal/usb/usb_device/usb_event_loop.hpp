/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file usb_event_loop.hpp
 * @brief USB Event Loop Header
 **/

#ifndef _USB_EVENT_LOOP_HPP_
#define _USB_EVENT_LOOP_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel_rt_server/usb/usb_functionfs_configure.hpp"
#include "hrpc/session_internal/usb/usb_control_protocol.hpp"

#include <mutex>
#include <unordered_map>

namespace anet_accel_rt
{

class UsbEventHandler
{
public:
    virtual ~UsbEventHandler() = default;
    virtual anet_accel_status handle_connect(usb_interface_t interface) = 0;
    virtual anet_accel_status handle_close(usb_interface_t interface) = 0;
};

class UsbEventLoop
{
public:
    UsbEventLoop(std::shared_ptr<FileDescriptor> control_ep_fd) : m_control_ep_fd(control_ep_fd), m_pending_opcode(UsbControlProtocolOpcode::INVALID)
    {}
    virtual ~UsbEventLoop() = default;

    anet_accel_status loop();
    anet_accel_status set_event_handler(uint32_t port, std::shared_ptr<UsbEventHandler> handler);
    anet_accel_status remove_event_handler(uint32_t port);

private:
    static constexpr size_t EVENT_BUFFER_SIZE = 64;

    anet_accel_status read_request(uint8_t request_code, size_t request_length, Buffer &event_buffer);
    anet_accel_status write_response(uint8_t request_code, size_t request_length);

    std::shared_ptr<UsbEventHandler> find_handler(uint32_t port);

    // These functions are not thread safe and should be called only from the event loop thread
    anet_accel_status open_interface(usb_interface_t interface, uint32_t session_group_id,
        std::shared_ptr<UsbEventHandler> handler);
    anet_accel_status close_interface(usb_interface_t interface, std::shared_ptr<UsbEventHandler> handler);
    anet_accel_status close_interfaces_by_session_group_id(uint32_t session_group_id);
    anet_accel_status drop_pending_request();

    std::shared_ptr<FileDescriptor> m_control_ep_fd;
    UsbControlProtocolOpcode m_pending_opcode;
    union {
        UsbConnectRequest connect_request;
        UsbCloseRequest close_request;
    } m_request;
    union {
        UsbConnectResponse connect_response;
        UsbCloseResponse close_response;
    } m_response;
    struct InterfaceInfo {
        uint32_t session_group_id;
        std::shared_ptr<UsbEventHandler> handler;
    };

    std::unordered_map<usb_interface_t, InterfaceInfo> m_active_interfaces;
    std::unordered_map<uint32_t, std::shared_ptr<UsbEventHandler>> m_listeners;
    std::mutex m_mutex;
};

} // namespace anet_accel_rt

#endif // _USB_EVENT_LOOP_HPP_