/* The device console on the Corstone simulators (specs/0074, ETU-3): the test program and the
 * runtime's log write straight to UART0, because the C library's stdio takes its buffers from the
 * heap, which the device image forbids. */
#include <stddef.h>

extern void corstone_uart_puts(const char* text);
extern void RegisterDebugLogCallback(void (*callback)(const char* text));

void anet_device_write(const char* text) { corstone_uart_puts(text); }

static void WriteRuntimeLog(const char* text) {
  anet_device_write(text);
  anet_device_write("\n");
}

__attribute__((constructor)) static void SendRuntimeLogToTheConsole(void) {
  RegisterDebugLogCallback(WriteRuntimeLog);
}
