#include "catch_amalgamated.hpp"
#include "service/modelguard/impl/ModelAuthorizationServiceImpl.h"

TEST_CASE("ModelAuthorizationServiceImpl hides authorization when the controlled tool is absent",
          "[service][model-authorization]") {
    anet::vision::service::ModelAuthorizationServiceImpl service("/definitely/not/anet-vision-model-provision");

    const auto status = service.Status();
    CHECK_FALSE(status.supported);
    CHECK_FALSE(status.authorized);
    CHECK(status.state == "unsupported");

    std::string path;
    std::string name;
    CHECK(service.CreateDeviceRequest(path, name) == anet::vision::util::ErrorEnum::OperationNotSupport);
    CHECK(path.empty());
    CHECK(name.empty());
    CHECK(service.InstallCertificate("/definitely/not/a-certificate") ==
          anet::vision::util::ErrorEnum::OperationNotSupport);
}
