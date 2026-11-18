#include <stdint.h>
#include <stdio.h>

int main(int argc, char** argv) {
  printf("Hello from Qualcomm Hexagon DSP bare-metal under hexagon-sim!\n");

  volatile int32_t a = 42;
  volatile int32_t b = 58;
  volatile int32_t sum = a + b;

  if (sum != 100) {
    printf("ALU check failed: %d + %d != 100\n", static_cast<int>(a),
           static_cast<int>(b));
    return 1;
  }

#if defined(HEXAGON)
  printf("Target: Qualcomm Hexagon DSP\n");
#endif

  printf("Hexagon smoke test passed!\n");
  return 0;
}
