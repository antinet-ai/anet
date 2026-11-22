/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file usb_session_noimpl_host.cpp
 * @brief USB AnetAccel Session No Implementation for when USB is not available/needed - host side
 **/

#include "hrpc/session_internal/usb/usb_session.hpp"

namespace anet_accel_rt
{

Expected<std::shared_ptr<ConnectionContext>> UsbConnectionContext::create_client_shared(const std::string &)
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

Expected<std::shared_ptr<UsbSession>> UsbSession::connect(std::shared_ptr<UsbConnectionContext>, uint16_t)
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

} // namespace anet_accel_rt
