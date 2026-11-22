/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file genai_server.hpp
 * @brief Base class for all GenAI servers
 **/

#ifndef _ANET_ACCEL_GENAI_SERVER_HPP_
#define _ANET_ACCEL_GENAI_SERVER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "common/utils.hpp"
#include "common/genai/session_wrapper/session_wrapper.hpp"
#include "common/genai/serializer/serializer.hpp"
#include "common/genai/connection_ports.hpp"

namespace anet_accel_rt
{
namespace genai
{


using Handler = std::function<Expected<Buffer>(const MemoryView &)>;

class GenAIServerManager
{
public:
    GenAIServerManager(std::shared_ptr<Session> session);
    virtual ~GenAIServerManager() = default;

    anet_accel_status flow();

protected:
    SessionWrapper m_session;
    std::unordered_map<AnetAccelGenAIActionID, Handler> m_dispatcher;
};


} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENAI_SERVER_HPP_ */
