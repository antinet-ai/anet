/* What board.c gives the NUCLEO-F401RE's programs, and what each program gives board.c
 * (specs/0132, specs/0133). */
#ifndef ANET_MICRO_STM32F401_BOARD_H_
#define ANET_MICRO_STM32F401_BOARD_H_

#include <stddef.h>
#include <stdint.h>

void anet_device_write(const char* text);
void anet_device_write_bytes(const uint8_t* bytes, size_t size);
void anet_board_wait_for_the_console_to_drain(void);

/* The program, started once the clock, the console and the C runtime are up. */
__attribute__((noreturn)) void anet_board_run(void);

/* Called after a fault has been reported on the console. */
__attribute__((noreturn)) void anet_board_stop_on_fault(void);

#endif
