/* The device console on the ESP32-S3 (specs/0112, ES3-4): a program's output goes to the USB serial
 * and JTAG console, and its exit code ends its run as a marker line, because nothing on the board
 * stops or reports a process. The program starts only when the host sends a byte: the console
 * reopens the port after the board restarts, and output written before then would be lost. It
 * runs on a task whose stack is this file's array, so the stack's ends can be named __stack_limit
 * and __stack_top at link time, as the other device images name theirs. */
#include <stdio.h>

#include "anet_esp_require.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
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
  usb_serial_jtag_driver_config_t driver = {.tx_buffer_size = 1024, .rx_buffer_size = 256};
  ANET_ESP_REQUIRE(usb_serial_jtag_driver_install(&driver));
  usb_serial_jtag_vfs_use_driver();
  uint8_t start;
  while (usb_serial_jtag_read_bytes(&start, 1, portMAX_DELAY) != 1) {
  }
  xTaskCreateStaticPinnedToCore(RunProgram, "anet_micro", ANET_MICRO_PROGRAM_STACK_BYTES, NULL,
                                tskIDLE_PRIORITY + 1, anet_micro_program_stack, &program_task, 1);
}
