/**
 * @file vdevice_generative.cpp
 * @brief VDeviceGenerative implementation
 **/

#include "anet_accel/generative/vdevice_generative.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "common/utils.hpp"
#include "common/internal_env_vars.hpp"
#include "hrpc/connection_context.hpp"
#include "hrpc/rpc_connection.hpp"
#include "vdevice/vdevice_hrpc_client.hpp"
#include "common/generative/session_wrapper/session_wrapper.hpp"


namespace anet_accel_rt
{
namespace generative
{

const std::string FILE_NOT_FOUND = "<file_not_found>";

Expected<std::shared_ptr<VDeviceGenerative>> VDeviceGenerative::create_shared()
{
    anet_accel_vdevice_params_t params {};
    CHECK_SUCCESS_AS_EXPECTED(anet_accel_init_vdevice_params(&params));
    return create_shared(params);
}

anet_accel_status VDeviceGenerative::validate_params(const anet_accel_vdevice_params_t &params)
{
    CHECK_AS_EXPECTED(params.device_count == 1, ANET_ACCEL_OUT_OF_PHYSICAL_DEVICES, "Only single device is supported!");
    CHECK_AS_EXPECTED(params.multi_process_service == false, ANET_ACCEL_NOT_SUPPORTED, "Working with multi-process service is not supported for Generative");
    CHECK_AS_EXPECTED(params.scheduling_algorithm != ANET_ACCEL_SCHEDULING_ALGORITHM_NONE, ANET_ACCEL_NOT_SUPPORTED, "Working without schecduler is not supported for Generative");

    return ANET_ACCEL_SUCCESS;
}

Expected<anet_accel_device_id_t> get_device_id(const anet_accel_vdevice_params_t &params)
{
    anet_accel_device_id_t device_id = {};

    TRY(auto device_ids, VDeviceHrpcClient::get_device_ids(params));
    std::strncpy(device_id.id, device_ids[0].c_str(), (device_ids[0].length() + 1));

    return device_id;
}

Expected<std::shared_ptr<VDeviceGenerative>> VDeviceGenerative::create_shared(const anet_accel_vdevice_params_t &params)
{
    CHECK_SUCCESS_AS_EXPECTED(validate_params(params));
    // When using socket-based hrpc-iface, there is no need to get device-id
    anet_accel_device_id_t device_id = {};
    if (!anet_accel_rt::VDevice::should_force_hrpc_client()) {
        TRY(device_id, get_device_id(params));
    }
    auto vdevice_generative = make_shared_nothrow<VDeviceGenerative>(device_id, params);
    CHECK_NOT_NULL(vdevice_generative, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return vdevice_generative;
}

VDeviceGenerative::VDeviceGenerative(anet_accel_device_id_t device_id, const anet_accel_vdevice_params_t &params) :
    m_device_id(device_id), m_vdevice_params(params)
{}

Expected<std::shared_ptr<GenerativeSession>> VDeviceGenerative::create_session(uint16_t port)
{
    return GenerativeSession::create_shared(port, m_device_id.id);
}

Expected<std::shared_ptr<GenerativeSession>> GenerativeSession::create_shared(uint16_t port, const std::string &device_id)
{
    TRY(auto session, Session::connect(port, device_id));
    auto session_wrapper_ptr = make_shared_nothrow<SessionWrapper>(session);
    CHECK_NOT_NULL_AS_EXPECTED(session_wrapper_ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    auto ptr = make_shared_nothrow<GenerativeSession>(session_wrapper_ptr);
    CHECK_NOT_NULL_AS_EXPECTED(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return ptr;
}

GenerativeSession::GenerativeSession(std::shared_ptr<SessionWrapper> session_wrapper) :
    m_session_wrapper(session_wrapper)
{}

anet_accel_status GenerativeSession::write(MemoryView buffer, std::chrono::milliseconds timeout)
{
    return m_session_wrapper->write(buffer, timeout);
}

Expected<size_t> GenerativeSession::read(MemoryView buffer, std::chrono::milliseconds timeout)
{
    return m_session_wrapper->read(buffer, timeout);
}

Expected<std::shared_ptr<Buffer>> GenerativeSession::read(std::chrono::milliseconds timeout)
{
    return m_session_wrapper->read(timeout);
}

Expected<std::string> GenerativeSession::get_ack(std::chrono::milliseconds timeout)
{
    // TODO (HRT-15334): - adjusting all ack's once server is written in cpp, validate the ack
    std::string server_ack(SERVER_ACK_SIZE, '\0');
    TRY(auto size, read(server_ack, timeout));
    return (0 == size)? "" : server_ack;
}

anet_accel_status GenerativeSession::send_file(const std::string &path)
{
    if ((BUILTIN == path)) {
        // Write the `BUILTIN` indicator
        auto status = write(path);
        CHECK_SUCCESS(status);
    } else {
        // Send file bytes
        TRY(auto file_data, read_binary_file(path, BufferStorageParams::create_dma()));
        auto status = write(MemoryView(file_data));
        CHECK_SUCCESS(status);
    }

    // Ack from server - finished sending data file
    TRY(auto ack, get_ack());
    CHECK(ack != FILE_NOT_FOUND, ANET_ACCEL_NOT_FOUND, "Builtin file does not exist");
    LOGGER__INFO("Sent file - '{}', Received ack from server - '{}'", path, ack);

    return ANET_ACCEL_SUCCESS;
}

} /* namespace generative */
} /* namespace anet_accel_rt */
