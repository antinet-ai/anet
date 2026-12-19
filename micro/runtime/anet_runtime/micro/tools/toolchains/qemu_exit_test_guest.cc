#include <stdio.h>

#ifndef QEMU_TEST_EXIT_CODE
#define QEMU_TEST_EXIT_CODE 0
#endif

int main() {
  // Deliberately omit trailing newline and fflush() so the test verifies that
  // C runtime exit() flushes buffered stdout before QEMU terminates.
  fprintf(stdout, "QEMU_FLUSH_EXIT_%d_OK", QEMU_TEST_EXIT_CODE);
  return QEMU_TEST_EXIT_CODE;
}
