// IStorageCleanService implementation — owns StorageSpace + PeriodicTimer lifecycle.

#pragma once

#include <cstdint>
#include <memory>

#include "service/infra/IStorageCleanService.h"
#include "service/infra/impl/StorageSpace.h"
#include "util/PeriodicTimer.h"

namespace anet::vision::service {

class StorageCleanServiceImpl final : public IStorageCleanService {
public:
    StorageCleanServiceImpl() = default;
    ~StorageCleanServiceImpl() override;

    StorageCleanServiceImpl(const StorageCleanServiceImpl&)            = delete;
    StorageCleanServiceImpl& operator=(const StorageCleanServiceImpl&) = delete;

    void Start() override;
    void Stop() override;

private:
    std::shared_ptr<anet::vision::StorageSpace> storage_;
    std::unique_ptr<anet::vision::PeriodicTimer> timer_;
    anet::vision::TaskId cleanTaskId_{0};
};

}  // namespace anet::vision::service
