/* The device console on the original ESP32 (specs/0122, E32-2): a program's output goes to UART0,
 * which the board's USB bridge carries to the host, and its exit code ends its run as a marker line,
 * because nothing on the board stops or reports a process. The program starts only when the host
 * sends a byte, so nothing it writes is lost while the host opens the port. It runs on a task
 * whose stack is this file's array, so the stack's ends can be named __stack_limit and
 * __stack_top at link time, as the other device images name theirs. */
#include <stdio.h>

#include "anet_esp_require.h"
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"

#define ANET_MICRO_PROGRAM_STACK_BYTES (32 * 1024)

extern int main(void);

__attribute__((aligned(16))) StackType_t
    anet_micro_program_stack[ANET_MICRO_PROGRAM_STACK_BYTES / sizeof(StackType_t)];
static StaticTask_t program_task;

void anet_device_write(const char* text) {
  fputs(text, stdout);
  fflush(stdout);
}

static void RunProgram(void* unused) {
  (void)unused;
  const int exit_code = main();
  printf("__ANET_MICRO_RUNTIME_EXIT_CODE=%d__\n", exit_code);
  fflush(stdout);
  vTaskDelete(NULL);
}

void app_main(void) {
  ANET_ESP_REQUIRE(uart_driver_install(UART_NUM_0, 1024, 1024, 0, NULL, 0));
  uart_vfs_dev_use_driver(UART_NUM_0);
  uint8_t start;
  while (uart_read_bytes(UART_NUM_0, &start, 1, portMAX_DELAY) != 1) {
  }
  xTaskCreateStaticPinnedToCore(RunProgram, "anet_micro", ANET_MICRO_PROGRAM_STACK_BYTES, NULL,
                                tskIDLE_PRIORITY + 1, anet_micro_program_stack, &program_task, 1);
}
