// IWatchDogService implementation — owns platform::WatchDog lifecycle.

#pragma once

#include <memory>

#include "service/system/IWatchDogService.h"

namespace anet::vision::platform {
class WatchDog;
}

namespace anet::vision::service {

class WatchDogServiceImpl final : public IWatchDogService {
public:
    WatchDogServiceImpl();
    ~WatchDogServiceImpl() override;

    WatchDogServiceImpl(const WatchDogServiceImpl&)            = delete;
    WatchDogServiceImpl& operator=(const WatchDogServiceImpl&) = delete;

    bool Start() override;
    bool Stop() override;

private:
    std::unique_ptr<anet::vision::platform::WatchDog> watchDog_;
};

}  // namespace anet::vision::service
