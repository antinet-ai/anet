/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file genai_server.cpp
 * @brief Implementation of the GenAIServerManager class
 **/

#include "genai_server.hpp"
#include "anet_accel/anet_accel_rt.h"

namespace anet_accel_rt
{
namespace genai
{

GenAIServerManager::GenAIServerManager(std::shared_ptr<Session> session) :
    m_session(session), m_dispatcher()
{}

anet_accel_status GenAIServerManager::flow()
{
    while (true) {
        TRY(auto request, m_session.read());
        TRY(auto action_id, GenAISerializerUtils::get_action_id(MemoryView(*request)));
        CHECK(contains(m_dispatcher, static_cast<AnetAccelGenAIActionID>(action_id)), ANET_ACCEL_INVALID_OPERATION, "Invalid action id: {}", action_id);
        TRY(auto reply, m_dispatcher.at(static_cast<AnetAccelGenAIActionID>(action_id))(MemoryView(*request)));
        CHECK_SUCCESS(m_session.write(MemoryView(reply)));
    }

    return ANET_ACCEL_SUCCESS;
}  


} /* namespace genai */
} /* namespace anet_accel_rt */
