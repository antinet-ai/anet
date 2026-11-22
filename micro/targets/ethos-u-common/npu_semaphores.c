/* The Ethos-U driver's semaphores from a fixed pool (specs/0074, ETU-3). The driver's bare-metal
 * defaults take each semaphore from the heap, which the device image forbids (specs/0069 MIC-15),
 * so this file replaces those weak hooks. The driver creates one semaphore per registered NPU and
 * one for drivers waiting to be reserved; four covers a chip with three NPUs. Taking a semaphore
 * waits for an event as the default does; the NPU's interrupt gives it. */
#include <stddef.h>
#include <stdint.h>

#define ANET_NPU_SEMAPHORE_POOL_SIZE 4

struct anet_npu_semaphore {
  volatile uint32_t count;
  uint32_t in_use;
};

static struct anet_npu_semaphore semaphore_pool[ANET_NPU_SEMAPHORE_POOL_SIZE];

void* ethosu_semaphore_create(void) {
  for (size_t index = 0; index < ANET_NPU_SEMAPHORE_POOL_SIZE; ++index) {
    if (!semaphore_pool[index].in_use) {
      semaphore_pool[index].in_use = 1;
      semaphore_pool[index].count = 0;
      return &semaphore_pool[index];
    }
  }
  /* The driver treats a null semaphore as a failed initialisation and reports it. */
  return NULL;
}

void ethosu_semaphore_destroy(void* semaphore) {
  ((struct anet_npu_semaphore*)semaphore)->in_use = 0;
}

int ethosu_semaphore_take(void* semaphore, uint64_t timeout) {
  struct anet_npu_semaphore* taken = (struct anet_npu_semaphore*)semaphore;
  if (timeout == 0) {
    if (taken->count > 0) {
      taken->count--;
      return 0;
    }
    return -1;
  }
  while (taken->count == 0) {
    __asm__ volatile("wfe");
  }
  taken->count--;
  return 0;
}

int ethosu_semaphore_give(void* semaphore) {
  ((struct anet_npu_semaphore*)semaphore)->count++;
  __asm__ volatile("sev");
  return 0;
}
