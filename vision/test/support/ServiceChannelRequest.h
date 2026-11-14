#pragma once

#include <string>
#include <utility>

#include "util/IRequestDispatcher.h"

namespace anet::vision::test {

inline constexpr const char* kServiceCallerPseudonym = "3f9a1c0d2b7e4a65";

inline RequestDispatchContext ServiceChannelContext(std::string uri,
                                                    std::string principal = kServiceCallerPseudonym) {
    RequestDispatchContext context;
    context.uri         = std::move(uri);
    context.principal   = std::move(principal);
    context.http_method = "POST";
    context.transport   = RequestTransport::kServiceChannel;
    return context;
}

inline bool DispatchFromService(IRequestDispatcher& dispatcher, std::string uri, const std::string& body,
                                std::string& response) {
    return dispatcher.DispatchRequest(ServiceChannelContext(std::move(uri)), body, response);
}

}  // namespace anet::vision::test
