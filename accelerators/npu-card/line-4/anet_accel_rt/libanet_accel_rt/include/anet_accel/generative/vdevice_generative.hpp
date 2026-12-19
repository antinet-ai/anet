/**
 * @file vdevice_generative.hpp
 * @brief This object represents the `VDevice` object for libanet_accel_rt-generative.
 * This is a temporary implementation until the gen-ai will use the hrpc vdevice.
 **/

#ifndef _ANET_ACCEL_GENERATIVE_VDEVICE_GENERATIVE_HPP_
#define _ANET_ACCEL_GENERATIVE_VDEVICE_GENERATIVE_HPP_

#include "anet_accel/anet_accel_session.hpp"
#include "anet_accel/generative/common.hpp"
#include "anet_accel/buffer.hpp"


namespace anet_accel_rt
{
namespace generative
{

// TODO (HRT-16126): - adjusting all ack's once server is written in cpp
const size_t SERVER_ACK_SIZE = 128;

// Forward decleration
class GenerativeSession;
class SessionWrapper;

class ANET_ACCEL_RTAPI VDeviceGenerative
{
public:
    static Expected<std::shared_ptr<VDeviceGenerative>> create_shared();
    static Expected<std::shared_ptr<VDeviceGenerative>> create_shared(const anet_accel_vdevice_params_t &params);

    VDeviceGenerative(VDeviceGenerative &&) = delete;
    VDeviceGenerative(const VDeviceGenerative &) = delete;
    VDeviceGenerative &operator=(VDeviceGenerative &&) = delete;
    VDeviceGenerative &operator=(const VDeviceGenerative &) = delete;
    virtual ~VDeviceGenerative() = default;

    Expected<std::shared_ptr<GenerativeSession>> create_session(uint16_t port);

    const anet_accel_vdevice_params_t get_params() const {
        return m_vdevice_params;
    }

    VDeviceGenerative(anet_accel_device_id_t device_id, const anet_accel_vdevice_params_t &params);
private:
    static anet_accel_status validate_params(const anet_accel_vdevice_params_t &params);

    anet_accel_device_id_t m_device_id;
    anet_accel_vdevice_params_t m_vdevice_params;
};

// TODO (HRT-16126): Delete this class
class ANET_ACCEL_RTAPI GenerativeSession
{
public:
    static Expected<std::shared_ptr<GenerativeSession>> create_shared(uint16_t port, const std::string &device_id);

    GenerativeSession(GenerativeSession &&) = delete;
    GenerativeSession(const GenerativeSession &) = delete;
    GenerativeSession &operator=(GenerativeSession &&) = delete;
    GenerativeSession &operator=(const GenerativeSession &) = delete;
    virtual ~GenerativeSession() = default;

    anet_accel_status write(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_WRITE_TIMEOUT);
    Expected<size_t> read(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);
    Expected<std::shared_ptr<Buffer>> read(std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    anet_accel_status send_file(const std::string &path);
    Expected<std::string> get_ack(std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    GenerativeSession(std::shared_ptr<SessionWrapper> session_wrapper);
private:
    std::shared_ptr<SessionWrapper> m_session_wrapper;
};

using VDevice = VDeviceGenerative;

} /* namespace generative */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENERATIVE_VDEVICE_GENERATIVE_HPP_ */
