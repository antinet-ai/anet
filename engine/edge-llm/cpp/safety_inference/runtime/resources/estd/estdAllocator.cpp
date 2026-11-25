#include "estdAllocator.h"

#include <atomic>

namespace anet_edge_llm::estd
{
namespace
{

class DefaultMemAllocator final : public ISafeMemAllocator
{
public:
    void* allocate(std::size_t sizeInBytes, std::size_t alignment) override
    {
        if (alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
        {
            return ::operator new(sizeInBytes, std::align_val_t{alignment});
        }
        return ::operator new(sizeInBytes);
    }

    void deallocate(void* input, std::size_t, std::size_t alignment) noexcept override
    {
        if (alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
        {
            ::operator delete(input, std::align_val_t{alignment});
        }
        else
        {
            ::operator delete(input);
        }
    }
};

// Atomic access protects the default pointer only; backend lifetime remains caller-managed.
std::atomic<ISafeMemAllocator*> sDefaultAllocator{nullptr};

ISafeMemAllocator& getDefaultMemAllocator() noexcept
{
    static DefaultMemAllocator sAllocator;
    return sAllocator;
}

} // namespace

ISafeMemAllocator* ControlledHostAllocGetter::get() noexcept
{
    auto* current = sDefaultAllocator.load(std::memory_order_acquire);
    return current == nullptr ? &getDefaultMemAllocator() : current;
}

void ControlledHostAllocGetter::setInternal(ISafeMemAllocator* allocator) noexcept
{
    sDefaultAllocator.store(allocator, std::memory_order_release);
}

void ControlledHostAllocGetter::reset() noexcept
{
    setInternal(nullptr);
}

} // namespace anet_edge_llm::estd
