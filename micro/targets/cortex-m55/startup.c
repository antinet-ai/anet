/* Reset path and console for the AN547 image: the vector table, switching on the floating-point
 * and Helium unit, and a console over semihosting that never touches the C library's stdio,
 * whose buffers come from the heap. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern uint32_t __stack_top;
extern uint32_t __stack_limit;
extern uint32_t __bss_start__;
extern uint32_t __bss_end__;
extern void initialise_monitor_handles(void);
extern void __libc_init_array(void);
extern int main(int argument_count, char** arguments);
void RegisterDebugLogCallback(void (*callback)(const char* text));

enum {
  kSemihostingOpen = 0x01,
  kSemihostingClose = 0x02,
  kSemihostingWriteText = 0x04,
  kSemihostingRead = 0x06,
  kSemihostingFileLength = 0x0C,
  kSemihostingOpenReadBinary = 1,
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

/* Reads a file from the directory the emulator runs in. Returns 0 and the file's length in
 * *size; the bytes are read only when the length fits in capacity. Returns -1 when the file
 * cannot be opened or read. */
int anet_device_read_file(const char* path, uint8_t* buffer, size_t capacity, size_t* size) {
  const uintptr_t open_arguments[] = {(uintptr_t)path, kSemihostingOpenReadBinary, strlen(path)};
  const int handle = SemihostingCall(kSemihostingOpen, open_arguments);
  if (handle < 0) {
    return -1;
  }
  const uintptr_t handle_argument[] = {(uintptr_t)handle};
  const int length = SemihostingCall(kSemihostingFileLength, handle_argument);
  int status = length < 0 ? -1 : 0;
  if (status == 0) {
    *size = (size_t)length;
    if (*size <= capacity) {
      const uintptr_t read_arguments[] = {(uintptr_t)handle, (uintptr_t)buffer, *size};
      /* The call answers with the number of bytes it did not read. */
      status = SemihostingCall(kSemihostingRead, read_arguments) == 0 ? 0 : -1;
    }
  }
  (void)SemihostingCall(kSemihostingClose, handle_argument);
  return status;
}

static void WriteRuntimeLog(const char* text) {
  anet_device_write(text);
  anet_device_write("\n");
}

__attribute__((constructor)) static void SendRuntimeLogToTheConsole(void) {
  RegisterDebugLogCallback(WriteRuntimeLog);
}

/* The C library's own start code asks the debugger where the stack is and moves the stack
 * pointer there; under QEMU that is the top of the boot memory, outside the stack the linker
 * script reserves (specs/0076). The image is therefore linked without it and starts here, on
 * the stack pointer the processor loads from the vector table. */
__attribute__((noreturn)) void Reset_Handler(void) {
  /* With the limit set, a stack that grows past the linker's stack region faults instead of
   * overwriting the data below it (specs/0076). */
  __asm__ volatile("msr msplim, %0" ::"r"(&__stack_limit));
  CPACR |= CPACR_CP10_CP11_FULL_ACCESS;
  __asm__ volatile("dsb\n isb" ::: "memory");
  for (uint32_t* word = &__bss_start__; word < &__bss_end__; ++word) {
    *word = 0;
  }
  initialise_monitor_handles();
  __libc_init_array();
  exit(main(0, NULL));
}

/* __libc_init_array calls these; the image has no .init or .fini code of its own. */
void _init(void) {}
void _fini(void) {}

/* The C++ runtime registers static objects' destructors against this module handle, which the
 * C library's start files would otherwise define. */
void* __dso_handle = &__dso_handle;

enum { kFaultExitCode = 98 };

#define SCB_CFSR (*(volatile uint32_t*)0xE000ED28u)
#define SCB_HFSR (*(volatile uint32_t*)0xE000ED2Cu)
#define SCB_MMFAR (*(volatile uint32_t*)0xE000ED34u)
#define SCB_BFAR (*(volatile uint32_t*)0xE000ED38u)

static void WriteRegister(const char* name, uint32_t value) {
  static const char kDigits[] = "0123456789abcdef";
  char text[16] = {' ', '0', 'x'};
  for (int digit = 0; digit < 8; ++digit) {
    text[3 + digit] = kDigits[(value >> (28 - 4 * digit)) & 0xFu];
  }
  text[11] = '\0';
  anet_device_write(name);
  anet_device_write(text);
  anet_device_write("\n");
}

/* Ends the run with its own exit code, so a fault is told apart from a failed test or from a
 * run that never ends. The frame is the one the processor stacked on entry: r0-r3, r12, lr, pc,
 * xpsr. */
__attribute__((noreturn, used)) static void StopOnFaultWithFrame(const uint32_t* frame) {
  anet_device_write("fault: the processor took an exception\n");
  WriteRegister("cfsr", SCB_CFSR);
  WriteRegister("hfsr", SCB_HFSR);
  WriteRegister("mmfar", SCB_MMFAR);
  WriteRegister("bfar", SCB_BFAR);
  WriteRegister("pc", frame[6]);
  WriteRegister("lr", frame[5]);
  _exit(kFaultExitCode);
}

__attribute__((naked, noreturn)) static void StopOnFault(void) {
  __asm__ volatile(
      "tst lr, #4\n"
      "ite eq\n"
      "mrseq r0, msp\n"
      "mrsne r0, psp\n"
      "b StopOnFaultWithFrame\n");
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
