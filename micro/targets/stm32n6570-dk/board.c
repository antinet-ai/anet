// Reset path, console and bring-up of the STM32N6570-DK image (specs/0105, N6-2). ST's start-up
// file supplies the vector table with the NPU's interrupts; its weak Reset_Handler is replaced
// here so the image starts and ends as the tier's other device images do: a stack limit, data
// copied and zeroed in the NPU's RAMs, a semihosting console the debugger shows, and exit(main()). ST's HAL runs on
// its reset clocks (HSI at 64 MHz) with the 1 ms tick its timeouts need, and the NPU's clock,
// RAMs and cache are switched on before main.
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "stm32n6/npu_backend.h"
#include "stm32n6xx_hal.h"

extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;
extern uint32_t _sstack;
extern void initialise_monitor_handles(void);
extern void __libc_init_array(void);
extern int main(int argument_count, char** arguments);
void RegisterDebugLogCallback(void (*callback)(const char* text));

enum { kSemihostingWriteText = 0x04, kFaultExitCode = 98, kBringUpExitCode = 96 };

static int SemihostingCall(int operation, const void* argument) {
  register int r0 __asm__("r0") = operation;
  register const void* r1 __asm__("r1") = argument;
  __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
  return r0;
}

void anet_device_write(const char* text) { (void)SemihostingCall(kSemihostingWriteText, text); }

static void WriteRuntimeLog(const char* text) {
  anet_device_write(text);
  anet_device_write("\n");
}

void SysTick_Handler(void) { HAL_IncTick(); }

__attribute__((constructor)) static void BringUpTheBoard(void) {
  RegisterDebugLogCallback(WriteRuntimeLog);
  MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_ICACTIVE_Msk;
  SCB_EnableICache();
  if (HAL_Init() != HAL_OK) {
    anet_device_write("bring-up: the HAL did not start its tick\n");
    _exit(kBringUpExitCode);
  }
  anet_micro_n6_bring_up_npu();
}

__attribute__((noreturn)) void Reset_Handler(void) {
  __asm__ volatile("msr msplim, %0" ::"r"(&_sstack));
  // Sets the vector table to ST's and gives the floating-point and Helium unit full access.
  SystemInit();
  // The image's data, stack and zeroed memory live in the NPU's RAMs (stm32n657.ld), which are
  // off after reset.
  anet_micro_n6_enable_npu_memories();
  for (uint32_t *from = &_sidata, *to = &_sdata; to < &_edata;) {
    *to++ = *from++;
  }
  for (uint32_t* word = &_sbss; word < &_ebss; ++word) {
    *word = 0;
  }
  __asm__ volatile("dsb\n isb" ::: "memory");
  initialise_monitor_handles();
  __libc_init_array();
  exit(main(0, NULL));
}

// __libc_init_array calls these; the image has no .init or .fini code of its own.
void _init(void) {}
void _fini(void) {}
void* __dso_handle = &__dso_handle;

static void WriteRegister(const char* name, uint32_t value) {
  static const char kDigits[] = "0123456789abcdef";
  char text[12] = {' ', '0', 'x'};
  for (int digit = 0; digit < 8; ++digit) {
    text[3 + digit] = kDigits[(value >> (28 - 4 * digit)) & 0xFu];
  }
  text[11] = '\0';
  anet_device_write(name);
  anet_device_write(text);
  anet_device_write("\n");
}

// Ends the run with its own exit code, so a fault is told apart from a failed test.
__attribute__((noreturn)) void HardFault_Handler(void) {
  anet_device_write("fault: the processor took an exception\n");
  WriteRegister("cfsr", SCB->CFSR);
  WriteRegister("hfsr", SCB->HFSR);
  WriteRegister("mmfar", SCB->MMFAR);
  WriteRegister("bfar", SCB->BFAR);
  _exit(kFaultExitCode);
}
