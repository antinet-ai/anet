// HttpClientImpl — Concrete IHttpClient implementation that delegates to anet::vision::network::http::H...

#include "service/network/impl/HttpClientImpl.h"

#include "network/http/HttpRequest.h"

namespace anet::vision::service {

HttpResponse HttpClientImpl::Get(const std::string& url, long connectTimeoutSec, long timeoutSec,
                                 const std::vector<std::pair<std::string, std::string>>& headers) {
    anet::vision::network::http::HttpStringHandler handler;
    anet::vision::network::http::HttpRequest httpReq(url, handler);

    for (const auto& header : headers) {
        httpReq.AppendHeader(header.first, header.second);
    }
    httpReq.SetConnectTimeout(connectTimeoutSec);
    httpReq.SetTimeout(timeoutSec);

    HttpResponse response;
    response.statusCode = httpReq.Submit(anet::vision::network::http::HttpRequestMethod::kGet);
    response.body       = handler.GetData();
    return response;
}

HttpResponse HttpClientImpl::Post(const std::string& url, const std::string& data,
                                  const std::string& contentType, long connectTimeoutSec, long timeoutSec,
                                  const std::vector<std::pair<std::string, std::string>>& headers) {
    anet::vision::network::http::HttpStringHandler handler;
    anet::vision::network::http::HttpRequest httpReq(url, handler);

    httpReq.AppendHeader("Expect", "");
    for (const auto& header : headers) {
        httpReq.AppendHeader(header.first, header.second);
    }
    httpReq.SetContentType(contentType);
    httpReq.SetData(data);
    httpReq.SetConnectTimeout(connectTimeoutSec);
    httpReq.SetTimeout(timeoutSec);

    HttpResponse response;
    response.statusCode = httpReq.Submit(anet::vision::network::http::HttpRequestMethod::kPost);
    response.body       = handler.GetData();
    return response;
}

}  // namespace anet::vision::service
