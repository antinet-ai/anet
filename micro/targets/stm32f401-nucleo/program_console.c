/* The start and end of the NUCLEO-F401RE's console programs, the tier's suite and the
 * board-families image (specs/0132, F4-3): a program starts only when the host sends a byte,
 * because the reader opens the port after the ST-LINK has flashed and reset the chip, and its
 * exit code ends the run as a marker line, because nothing on the board reports a process. */
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "board.h"
#include "stm32f4xx.h"

extern int main(int argument_count, char** arguments);

enum { kInternalOscillatorHz = 16000000, kFaultExitCode = 98 };

static void WaitForTheHostToStart(void) {
  while ((USART2->SR & USART_SR_RXNE) == 0) {
  }
  (void)USART2->DR;
}

static void WriteUnsigned(uint32_t value) {
  char text[11];
  size_t position = sizeof(text) - 1;
  text[position] = '\0';
  do {
    text[--position] = (char)('0' + value % 10);
    value /= 10;
  } while (value != 0);
  anet_device_write(&text[position]);
}

/* The core clock as the clock registers set it, so the console shows what the chip runs at
 * rather than what the code meant to set (F4-2). */
static void WriteTheCoreClock(void) {
  const uint32_t pll = RCC->PLLCFGR;
  const uint32_t input_divider = (pll & RCC_PLLCFGR_PLLM) >> RCC_PLLCFGR_PLLM_Pos;
  const uint32_t multiplier = (pll & RCC_PLLCFGR_PLLN) >> RCC_PLLCFGR_PLLN_Pos;
  const uint32_t system_divider = (((pll & RCC_PLLCFGR_PLLP) >> RCC_PLLCFGR_PLLP_Pos) + 1) * 2;
  const int runs_on_pll = (RCC->CFGR & RCC_CFGR_SWS) == RCC_CFGR_SWS_PLL;
  const uint32_t hertz = runs_on_pll ? kInternalOscillatorHz / input_divider * multiplier /
                                           system_divider
                                     : kInternalOscillatorHz;
  anet_device_write(runs_on_pll ? "clock: pll from hsi, " : "clock: hsi, ");
  WriteUnsigned(hertz);
  anet_device_write(" Hz\n");
}

void anet_board_run(void) {
  WaitForTheHostToStart();
  WriteTheCoreClock();
  exit(main(0, NULL));
}

/* Ends a faulted run with its own exit code, so a fault is told apart from a failed test or
 * from a run that never ends. */
void anet_board_stop_on_fault(void) { _exit(kFaultExitCode); }

__attribute__((noreturn)) void _exit(int exit_code) {
  anet_device_write("__ANET_MICRO_RUNTIME_EXIT_CODE=");
  WriteUnsigned((uint32_t)exit_code);
  anet_device_write("__\n");
  anet_board_wait_for_the_console_to_drain();
  for (;;) {
    __WFI();
  }
}
