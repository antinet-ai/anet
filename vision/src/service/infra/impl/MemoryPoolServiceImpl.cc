// MemoryPoolServiceImpl owns the memory pool lifecycle.

#include "service/infra/impl/MemoryPoolServiceImpl.h"

#include "mem/IDeviceContext.h"
#include "mem/MemoryPoolMng.h"
#ifdef ANET_VISION_NN_USE_SOPHON_BACKEND
#include "mem/AllocatorSophon.h"
#else
#include "mem/AllocatorCpu.h"
#endif
#include "service/detail/ServiceRegistry.h"
#include "util/Log.h"

namespace anet::vision::service {

MemoryPoolServiceImpl::MemoryPoolServiceImpl() {
#ifdef ANET_VISION_NN_USE_SOPHON_BACKEND
    auto allocator = std::make_unique<anet::vision::mem::AllocatorSophon>(
        ServiceRegistry::Instance().Get<anet::vision::mem::IDeviceContext>());
#else
    auto allocator = std::make_unique<anet::vision::mem::AllocatorCpu>();
#endif
    pool_ = std::make_unique<anet::vision::mem::MemoryPoolMng>(std::move(allocator));
    anet::vision::mem::SetMemoryPoolContext(pool_.get());
    LOG_INFO("{}", "MemoryPoolServiceImpl: pool initialized and context registered");
}

MemoryPoolServiceImpl::~MemoryPoolServiceImpl() {
    LOG_INFO("{}", "MemoryPoolServiceImpl: destroying pool");
    anet::vision::mem::SetMemoryPoolContext(nullptr);
    pool_.reset();
}

}  // namespace anet::vision::service
