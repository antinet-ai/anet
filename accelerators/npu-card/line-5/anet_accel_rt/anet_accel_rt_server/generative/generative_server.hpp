/**
 * @file generative_server.hpp
 * @brief Base class for all Generative servers
 **/

#ifndef _ANET_ACCEL_GENERATIVE_SERVER_HPP_
#define _ANET_ACCEL_GENERATIVE_SERVER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "common/utils.hpp"
#include "common/generative/session_wrapper/session_wrapper.hpp"
#include "common/generative/serializer/serializer.hpp"
#include "common/generative/connection_ports.hpp"

namespace anet_accel_rt
{
namespace generative
{


using Handler = std::function<Expected<Buffer>(const MemoryView &)>;

class GenerativeServerManager
{
public:
    GenerativeServerManager(std::shared_ptr<Session> session);
    virtual ~GenerativeServerManager() = default;

    anet_accel_status flow();

protected:
    SessionWrapper m_session;
    std::unordered_map<AnetAccelGenerativeActionID, Handler> m_dispatcher;
};


} /* namespace generative */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENERATIVE_SERVER_HPP_ */
