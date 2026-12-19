#ifndef ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_IBUFFER_ALLOCATOR_H_
#define ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_IBUFFER_ALLOCATOR_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// Interface classes that the ANET_MICRO_RUNTIME framework relies on to get buffers it needs.
// There are two types of buffers that the ANET_MICRO_RUNTIME framework requires: persistent
// and non-persistent. Persistent buffers, once allocated, are never freed by
// the ANET_MICRO_RUNTIME framework. Non-persist buffers can be allocated and deallocated by
// the ANET_MICRO_RUNTIME framework. This file defines two interfaces classes that ANET_MICRO_RUNTIME
// framework will rely on to manage these buffers.

// Interface class for managing persistent buffers.
class IPersistentBufferAllocator {
 public:
  IPersistentBufferAllocator() {}
  virtual ~IPersistentBufferAllocator() {}

  // Allocates persistent memory. The persistent buffer is never freed.
  virtual uint8_t* AllocatePersistentBuffer(size_t size, size_t alignment) = 0;

  // Returns the size of all persistent allocations in bytes.
  virtual size_t GetPersistentUsedBytes() const = 0;
};

// Interface class for managing non-persistent buffers.
// The default non-persistent buffers are temp buffers that are not resizable.
// Support of at least one resizable buffer is required.
class INonPersistentBufferAllocator {
 public:
  INonPersistentBufferAllocator() {}
  virtual ~INonPersistentBufferAllocator() {}

  // Allocates a temporary buffer. This buffer is not resizable.
  virtual uint8_t* AllocateTemp(size_t size, size_t alignment) = 0;

  // Signals that a temporary buffer is no longer needed.
  virtual void DeallocateTemp(uint8_t* buf) = 0;

  // Returns true if all temporary buffers are already deallocated.
  virtual bool IsAllTempDeallocated() = 0;

  // Signals that all temporary allocations can be reclaimed. ANET_MICRO_RUNTIME calls this
  // API when it knows that all temporary buffers that it requested has been
  // deallocated. The goal of API is to facilitate implementations of
  // INonPersistentBufferAllocator can reuse buffer with some reasonable
  // complexity.
  virtual AnetRuntimeStatus ResetTempAllocations() = 0;

  // Returns a buffer that is resizable viable ResizeBuffer().
  virtual uint8_t* AllocateResizableBuffer(size_t size, size_t alignment) = 0;

  // Resizes a buffer that is previously returned by the
  // AllocateResizableBuffer.
  virtual AnetRuntimeStatus ResizeBuffer(uint8_t* resizable_buf, size_t size,
                                    size_t alignment) = 0;

  // Frees up the memory occupied by the resizable buffer.
  virtual AnetRuntimeStatus DeallocateResizableBuffer(uint8_t* resizable_buf) = 0;

  // Returns a pointer pointing to the start of the overlay memory, which is
  // used for activation tensors and scratch buffers by kernels at Invoke stage.
  virtual uint8_t* GetOverlayMemoryAddress() const = 0;

  // Reserves the size of the overlay memory. This overlay is reserved for the
  // kernels at Invoke stage. This is referred to as the overlay because before
  // Invoket state, the same memory can be used for temp buffers. The layout of
  // the memory is planned by the memory planner separately at Invoke stage.
  virtual AnetRuntimeStatus ReserveNonPersistentOverlayMemory(size_t size,
                                                         size_t alignment) = 0;

  // Returns the size of non-persistent buffer in use.
  virtual size_t GetNonPersistentUsedBytes() const = 0;

  // Returns the number of bytes available with a given alignment. This number
  // takes in account any temporary allocations.
  virtual size_t GetAvailableMemory(size_t alignment) const = 0;
};

}  // namespace micro

using micro::INonPersistentBufferAllocator;
using micro::IPersistentBufferAllocator;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_IBUFFER_ALLOCATOR_H_
