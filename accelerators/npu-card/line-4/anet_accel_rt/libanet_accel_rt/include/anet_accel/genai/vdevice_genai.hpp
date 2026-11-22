/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdevice_genai.hpp
 * @brief This object represents the `VDevice` object for libanet_accel_rt-genai.
 * This is a temporary implementation until the gen-ai will use the hrpc vdevice.
 **/

#ifndef _ANET_ACCEL_GENAI_VDEVICE_GENAI_HPP_
#define _ANET_ACCEL_GENAI_VDEVICE_GENAI_HPP_

#include "anet_accel/anet_accel_session.hpp"
#include "anet_accel/genai/common.hpp"
#include "anet_accel/buffer.hpp"


namespace anet_accel_rt
{
namespace genai
{

// TODO (HRT-16126): - adjusting all ack's once server is written in cpp
const size_t SERVER_ACK_SIZE = 128;

// Forward decleration
class GenAISession;
class SessionWrapper;

class ANET_ACCEL_RTAPI VDeviceGenAI
{
public:
    static Expected<std::shared_ptr<VDeviceGenAI>> create_shared();
    static Expected<std::shared_ptr<VDeviceGenAI>> create_shared(const anet_accel_vdevice_params_t &params);

    VDeviceGenAI(VDeviceGenAI &&) = delete;
    VDeviceGenAI(const VDeviceGenAI &) = delete;
    VDeviceGenAI &operator=(VDeviceGenAI &&) = delete;
    VDeviceGenAI &operator=(const VDeviceGenAI &) = delete;
    virtual ~VDeviceGenAI() = default;

    Expected<std::shared_ptr<GenAISession>> create_session(uint16_t port);

    const anet_accel_vdevice_params_t get_params() const {
        return m_vdevice_params;
    }

    VDeviceGenAI(anet_accel_device_id_t device_id, const anet_accel_vdevice_params_t &params);
private:
    static anet_accel_status validate_params(const anet_accel_vdevice_params_t &params);

    anet_accel_device_id_t m_device_id;
    anet_accel_vdevice_params_t m_vdevice_params;
};

// TODO (HRT-16126): Delete this class
class ANET_ACCEL_RTAPI GenAISession
{
public:
    static Expected<std::shared_ptr<GenAISession>> create_shared(uint16_t port, const std::string &device_id);

    GenAISession(GenAISession &&) = delete;
    GenAISession(const GenAISession &) = delete;
    GenAISession &operator=(GenAISession &&) = delete;
    GenAISession &operator=(const GenAISession &) = delete;
    virtual ~GenAISession() = default;

    anet_accel_status write(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_WRITE_TIMEOUT);
    Expected<size_t> read(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);
    Expected<std::shared_ptr<Buffer>> read(std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    anet_accel_status send_file(const std::string &path);
    Expected<std::string> get_ack(std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    GenAISession(std::shared_ptr<SessionWrapper> session_wrapper);
private:
    std::shared_ptr<SessionWrapper> m_session_wrapper;
};

using VDevice = VDeviceGenAI;

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENAI_VDEVICE_GENAI_HPP_ */
