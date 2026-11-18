#ifndef ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_PERSISTENT_ARENA_BUFFER_ALLOCATOR_H_
#define ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_PERSISTENT_ARENA_BUFFER_ALLOCATOR_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/arena_allocator/ibuffer_allocator.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

// PersistentArenaBufferAllocator is an implementation of
// IPersistentBufferAllocator interface on an arena that is dedicated for
// persistent buffers.
class PersistentArenaBufferAllocator : public IPersistentBufferAllocator {
 public:
  PersistentArenaBufferAllocator(uint8_t* buffer, size_t buffer_size);
  ~PersistentArenaBufferAllocator() override;

  // Allocates persistent memory. The persistent buffer is never freed.
  // Returns nullptr if errors occurred.
  uint8_t* AllocatePersistentBuffer(size_t size, size_t alignment) override;

  // Returns the size of all persistent allocations in bytes.
  size_t GetPersistentUsedBytes() const override;

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
 private:
  // The memory arena that this allocator manages.
  uint8_t* const buffer_head_;
  uint8_t* const buffer_tail_;

  // The whole region is split into two parts:
  // tail_temp_ to buffer_tail_ contains allocated buffers;
  // buffer_head_ to tail_temp_ - 1 belongs to still available spaces.
  // So in essence, the allocated region grows from the bottom and emulates
  // SingleArenaBufferAllocator's persistent part.
  uint8_t* tail_temp_;
};

}  // namespace micro

using micro::PersistentArenaBufferAllocator;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_ARENA_ALLOCATOR_PERSISTENT_ARENA_BUFFER_ALLOCATOR_H_
