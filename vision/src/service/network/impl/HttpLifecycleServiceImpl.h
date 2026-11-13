#pragma once

#include <functional>
#include <memory>

#include "service/network/IHttpLifecycle.h"
#include "util/IRequestDispatcher.h"

namespace anet::vision::network::http {
class HttpServer;
}  // namespace anet::vision::network::http

namespace anet::vision::service {

class HttpLifecycleServiceImpl final : public IHttpLifecycle {
public:
    using DispatcherFactory = std::function<std::unique_ptr<anet::vision::IRequestDispatcher>()>;

    /// @param dispatcher_factory  Factory that creates IRequestDispatcher instances
    ///                            for the HTTP thread pool.
    explicit HttpLifecycleServiceImpl(DispatcherFactory dispatcher_factory);
    ~HttpLifecycleServiceImpl() override;

    HttpLifecycleServiceImpl(const HttpLifecycleServiceImpl&)            = delete;
    HttpLifecycleServiceImpl& operator=(const HttpLifecycleServiceImpl&) = delete;

    // IHttpLifecycle
    void InitHttpServer(const std::string& host, uint16_t port) override;
    void RunHttpLoop() override;
    void RequestHttpStop() noexcept override;
    void StopHttpServer() override;

private:
    std::unique_ptr<anet::vision::network::http::HttpServer> http_server_;
    DispatcherFactory dispatcher_factory_;
};

}  // namespace anet::vision::service
