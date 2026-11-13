// Owns the memory pool and publishes its context for mem::GetMemoryPool().

#pragma once

#include <memory>

namespace anet::vision::mem {
class MemoryPoolMng;
}

namespace anet::vision::service {

class MemoryPoolServiceImpl final {
public:
    MemoryPoolServiceImpl();
    ~MemoryPoolServiceImpl();

    MemoryPoolServiceImpl(const MemoryPoolServiceImpl&)            = delete;
    MemoryPoolServiceImpl& operator=(const MemoryPoolServiceImpl&) = delete;

private:
    std::unique_ptr<anet::vision::mem::MemoryPoolMng> pool_;
};

}  // namespace anet::vision::service
