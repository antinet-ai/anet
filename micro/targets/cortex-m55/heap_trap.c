/* Every heap entry point is linked here instead of to the C library (see device.cmake), so a
 * heap allocation anywhere in the image ends the run with exit code 97 and the entry's name
 * (specs/0069, MIC-15). */
#include <stddef.h>
#include <unistd.h>

void anet_device_write(const char* text);

enum { kHeapUsedExitCode = 97 };

__attribute__((noreturn)) static void StopOnHeapUse(const char* entry) {
  anet_device_write("heap allocation attempted: ");
  anet_device_write(entry);
  anet_device_write("\n");
  _exit(kHeapUsedExitCode);
}

#define ANET_HEAP_TRAP(symbol, ...)                                  \
  __attribute__((noreturn)) void __wrap_##symbol(__VA_ARGS__) {      \
    StopOnHeapUse(#symbol);                                          \
  }

ANET_HEAP_TRAP(malloc, size_t size)
ANET_HEAP_TRAP(free, void* pointer)
ANET_HEAP_TRAP(calloc, size_t count, size_t size)
ANET_HEAP_TRAP(realloc, void* pointer, size_t size)
ANET_HEAP_TRAP(_malloc_r, void* reentrancy, size_t size)
ANET_HEAP_TRAP(_free_r, void* reentrancy, void* pointer)
ANET_HEAP_TRAP(_calloc_r, void* reentrancy, size_t count, size_t size)
ANET_HEAP_TRAP(_realloc_r, void* reentrancy, void* pointer, size_t size)
ANET_HEAP_TRAP(_Znwj, size_t size)
ANET_HEAP_TRAP(_Znaj, size_t size)
ANET_HEAP_TRAP(_ZdlPv, void* pointer)
ANET_HEAP_TRAP(_ZdaPv, void* pointer)
ANET_HEAP_TRAP(_ZdlPvj, void* pointer, size_t size)
ANET_HEAP_TRAP(_ZdaPvj, void* pointer, size_t size)
