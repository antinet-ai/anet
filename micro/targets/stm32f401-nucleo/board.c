/* Reset path, clock, console and faults of every NUCLEO-F401RE image (specs/0132, F4-2 and F4-3;
 * specs/0133). The core runs at 84 MHz from the internal 16 MHz oscillator through the PLL, so an
 * image runs on every board revision whether or not the ST-LINK feeds the target a clock. The
 * console is USART2, which the board wires to the ST-LINK's virtual serial port. After the reset
 * path, the image's program starts at anet_board_run: the tier's console programs
 * (program_console.c) or the link firmware (firmware/link_firmware.c). */
#include <stddef.h>
#include <stdint.h>

#include "board.h"
#include "stm32f4xx.h"

extern uint32_t __stack_top;
extern uint32_t __data_load__;
extern uint32_t __data_start__;
extern uint32_t __data_end__;
extern uint32_t __bss_start__;
extern uint32_t __bss_end__;
extern void __libc_init_array(void);
void RegisterDebugLogCallback(void (*callback)(const char* text));

enum {
  kPllInputDivider = 16,
  kPllMultiplier = 336,
  kPllSystemDivider = 4,
  kPllUsbDivider = 7,
  kApb1Hz = 42000000,
  kConsoleBaud = 115200,
  kCoreExceptionCount = 16,
  kInterruptCount = 85,
};

void anet_device_write_bytes(const uint8_t* bytes, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    while ((USART2->SR & USART_SR_TXE) == 0) {
    }
    USART2->DR = bytes[index];
  }
}

void anet_device_write(const char* text) {
  size_t length = 0;
  while (text[length] != '\0') {
    ++length;
  }
  anet_device_write_bytes((const uint8_t*)text, length);
}

void anet_board_wait_for_the_console_to_drain(void) {
  while ((USART2->SR & USART_SR_TC) == 0) {
  }
}

static void WriteRuntimeLog(const char* text) {
  anet_device_write(text);
  anet_device_write("\n");
}

__attribute__((constructor)) static void SendRuntimeLogToTheConsole(void) {
  RegisterDebugLogCallback(WriteRuntimeLog);
}

/* 84 MHz is the part's top speed and needs two flash wait states at 3.3 V, voltage scale 2 (the
 * reset value) and APB1 at no more than 42 MHz (datasheet DS9716, tables 6 and 15). */
static void RunAt84MegahertzFromTheInternalOscillator(void) {
  FLASH->ACR = FLASH_ACR_PRFTEN | FLASH_ACR_ICEN | FLASH_ACR_DCEN | FLASH_ACR_LATENCY_2WS;
  while ((FLASH->ACR & FLASH_ACR_LATENCY) != FLASH_ACR_LATENCY_2WS) {
  }
  RCC->PLLCFGR = (kPllInputDivider << RCC_PLLCFGR_PLLM_Pos) |
                 (kPllMultiplier << RCC_PLLCFGR_PLLN_Pos) |
                 (((kPllSystemDivider / 2) - 1) << RCC_PLLCFGR_PLLP_Pos) |
                 RCC_PLLCFGR_PLLSRC_HSI | (kPllUsbDivider << RCC_PLLCFGR_PLLQ_Pos);
  RCC->CR |= RCC_CR_PLLON;
  while ((RCC->CR & RCC_CR_PLLRDY) == 0) {
  }
  RCC->CFGR = RCC_CFGR_HPRE_DIV1 | RCC_CFGR_PPRE1_DIV2 | RCC_CFGR_PPRE2_DIV1 | RCC_CFGR_SW_PLL;
  while ((RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_PLL) {
  }
}

/* PA2 (transmit) and PA3 (receive) in alternate function 7, 8 data bits, no parity, one stop
 * bit. */
static void StartTheConsole(void) {
  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
  RCC->APB1ENR |= RCC_APB1ENR_USART2EN;
  __DSB();
  GPIOA->MODER = (GPIOA->MODER & ~(GPIO_MODER_MODER2 | GPIO_MODER_MODER3)) |
                 GPIO_MODER_MODER2_1 | GPIO_MODER_MODER3_1;
  GPIOA->AFR[0] = (GPIOA->AFR[0] & ~(GPIO_AFRL_AFSEL2 | GPIO_AFRL_AFSEL3)) |
                  (7u << GPIO_AFRL_AFSEL2_Pos) | (7u << GPIO_AFRL_AFSEL3_Pos);
  USART2->BRR = (kApb1Hz + kConsoleBaud / 2) / kConsoleBaud;
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;
}

__attribute__((noreturn)) void Reset_Handler(void) {
  SCB->CPACR |= (3u << (10 * 2)) | (3u << (11 * 2));
  __DSB();
  __ISB();
  for (uint32_t *from = &__data_load__, *to = &__data_start__; to < &__data_end__;) {
    *to++ = *from++;
  }
  for (uint32_t* word = &__bss_start__; word < &__bss_end__; ++word) {
    *word = 0;
  }
  RunAt84MegahertzFromTheInternalOscillator();
  StartTheConsole();
  __libc_init_array();
  anet_board_run();
}

/* __libc_init_array calls these; the image has no .init or .fini code of its own. */
void _init(void) {}
void _fini(void) {}
/* The C++ runtime registers static objects' destructors against this module handle, which the
 * C library's start files would otherwise define. */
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

/* Reports the fault and hands it to the program, which ends a console run with its own exit code
 * and restarts the link firmware. The frame is the one the processor stacked on entry: r0-r3,
 * r12, lr, pc, xpsr. */
__attribute__((noreturn, used)) static void StopOnFaultWithFrame(const uint32_t* frame) {
  anet_device_write("fault: the processor took an exception\n");
  WriteRegister("cfsr", SCB->CFSR);
  WriteRegister("hfsr", SCB->HFSR);
  WriteRegister("mmfar", SCB->MMFAR);
  WriteRegister("bfar", SCB->BFAR);
  WriteRegister("pc", frame[6]);
  WriteRegister("lr", frame[5]);
  anet_board_stop_on_fault();
}

__attribute__((naked, noreturn)) static void StopOnFault(void) {
  __asm__ volatile(
      "tst lr, #4\n"
      "ite eq\n"
      "mrseq r0, msp\n"
      "mrsne r0, psp\n"
      "b StopOnFaultWithFrame\n");
}

/* The only interrupt any image enables is the console's receive in the link firmware; an image
 * that does not define it leaves it at the fault stop. */
void USART2_IRQHandler(void) __attribute__((weak, noreturn, alias("StopOnFault")));

typedef void (*VectorEntry)(void);

/* Initial stack pointer and reset, then every exception and interrupt at the fault stop except
 * USART2's (interrupt 38). */
__attribute__((section(".vectors"), used)) const VectorEntry
    anet_vector_table[kCoreExceptionCount + kInterruptCount] = {
        [0] = (VectorEntry)(uintptr_t)&__stack_top,
        [1] = Reset_Handler,
        [2 ... kCoreExceptionCount + USART2_IRQn - 1] = StopOnFault,
        [kCoreExceptionCount + USART2_IRQn] = USART2_IRQHandler,
        [kCoreExceptionCount + USART2_IRQn + 1 ... kCoreExceptionCount + kInterruptCount - 1] =
            StopOnFault,
};
