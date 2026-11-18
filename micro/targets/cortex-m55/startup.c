/* Reset path and console for the AN547 image: the vector table, switching on the floating-point
 * and Helium unit, and a console over semihosting that never touches the C library's stdio,
 * whose buffers come from the heap. */
#include <stdint.h>
#include <string.h>

extern void _start(void);
extern uint32_t __stack_top;
void RegisterDebugLogCallback(void (*callback)(const char* text));

enum {
  kSemihostingWriteText = 0x04,
};

/* Coprocessor Access Control Register: CP10 and CP11 full access enables both the
 * floating-point unit and the M-Profile Vector Extension. */
#define CPACR (*(volatile uint32_t*)0xE000ED88u)
#define CPACR_CP10_CP11_FULL_ACCESS (0xFu << 20)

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

__attribute__((constructor)) static void SendRuntimeLogToTheConsole(void) {
  RegisterDebugLogCallback(WriteRuntimeLog);
}

__attribute__((noreturn)) void Reset_Handler(void) {
  CPACR |= CPACR_CP10_CP11_FULL_ACCESS;
  __asm__ volatile("dsb\n isb" ::: "memory");
  _start();
  for (;;) {
  }
}

__attribute__((noreturn)) static void StopOnFault(void) {
  anet_device_write("fault: the processor took an exception\n");
  for (;;) {
    __asm__ volatile("bkpt 0x00");
  }
}

typedef void (*VectorEntry)(void);

/* Initial stack pointer, reset, then NMI, HardFault, MemManage, BusFault, UsageFault and
 * SecureFault, every one of which ends the run with a message. */
__attribute__((section(".vectors"), used)) const VectorEntry anet_vector_table[] = {
    (VectorEntry)(uintptr_t)&__stack_top,
    Reset_Handler,
    StopOnFault,
    StopOnFault,
    StopOnFault,
    StopOnFault,
    StopOnFault,
    StopOnFault,
};
