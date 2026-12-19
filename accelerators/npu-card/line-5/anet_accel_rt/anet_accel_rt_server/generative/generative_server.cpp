/**
 * @file generative_server.cpp
 * @brief Implementation of the GenerativeServerManager class
 **/

#include "generative_server.hpp"
#include "anet_accel/anet_accel_rt.h"

namespace anet_accel_rt
{
namespace generative
{

GenerativeServerManager::GenerativeServerManager(std::shared_ptr<Session> session) :
    m_session(session), m_dispatcher()
{}

anet_accel_status GenerativeServerManager::flow()
{
    while (true) {
        TRY(auto request, m_session.read());
        TRY(auto action_id, GenerativeSerializerUtils::get_action_id(MemoryView(*request)));
        CHECK(contains(m_dispatcher, static_cast<AnetAccelGenerativeActionID>(action_id)), ANET_ACCEL_INVALID_OPERATION, "Invalid action id: {}", action_id);
        TRY(auto reply, m_dispatcher.at(static_cast<AnetAccelGenerativeActionID>(action_id))(MemoryView(*request)));
        CHECK_SUCCESS(m_session.write(MemoryView(reply)));
    }

    return ANET_ACCEL_SUCCESS;
}  


} /* namespace generative */
} /* namespace anet_accel_rt */
