/* Reset path and console for the AN547 image: the vector table, switching on the floating-point
 * and Helium unit, and a console over semihosting that never touches the C library's stdio,
 * whose buffers come from the heap. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern uint32_t __stack_top;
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

/* Ends the run with its own exit code, so a fault is told apart from a failed test or from a
 * run that never ends. */
__attribute__((noreturn)) static void StopOnFault(void) {
  anet_device_write("fault: the processor took an exception\n");
  _exit(kFaultExitCode);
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
