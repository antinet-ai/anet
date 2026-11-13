// Concrete IHttpClient implementation that delegates to anet::vision::network::http::HttpRequest.

#pragma once

#include "service/network/IHttpClient.h"

namespace anet::vision::service {

class HttpClientImpl final : public IHttpClient {
public:
    HttpResponse Get(const std::string& url, long connectTimeoutSec = 2, long timeoutSec = 3,
                     const std::vector<std::pair<std::string, std::string>>& headers = {}) override;

    HttpResponse Post(const std::string& url, const std::string& data,
                      const std::string& contentType = "application/json", long connectTimeoutSec = 2,
                      long timeoutSec                                                 = 3,
                      const std::vector<std::pair<std::string, std::string>>& headers = {}) override;
};

}  // namespace anet::vision::service
