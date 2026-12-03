/* Reset path, clock and console of the NUCLEO-F401RE image (specs/0132, F4-2 and F4-3). The core
 * runs at 84 MHz from the internal 16 MHz oscillator through the PLL, so the image runs on every
 * board revision whether or not the ST-LINK feeds the target a clock. The console is USART2, which
 * the board wires to the ST-LINK's virtual serial port; a program starts only when the host sends
 * a byte, because the reader opens the port after the ST-LINK has flashed and reset the chip, and
 * its exit code ends the run as a marker line, because nothing on the board reports a process. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "stm32f4xx.h"

extern uint32_t __stack_top;
extern uint32_t __data_load__;
extern uint32_t __data_start__;
extern uint32_t __data_end__;
extern uint32_t __bss_start__;
extern uint32_t __bss_end__;
extern void __libc_init_array(void);
extern int main(int argument_count, char** arguments);
void RegisterDebugLogCallback(void (*callback)(const char* text));

enum {
  kInternalOscillatorHz = 16000000,
  kPllInputDivider = 16,
  kPllMultiplier = 336,
  kPllSystemDivider = 4,
  kPllUsbDivider = 7,
  kApb1Hz = 42000000,
  kConsoleBaud = 115200,
  kFaultExitCode = 98,
};

void anet_device_write(const char* text) {
  for (const char* character = text; *character != '\0'; ++character) {
    while ((USART2->SR & USART_SR_TXE) == 0) {
    }
    USART2->DR = (uint8_t)*character;
  }
}

static void WaitForTheConsoleToDrain(void) {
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
  WaitForTheHostToStart();
  WriteTheCoreClock();
  exit(main(0, NULL));
}

__attribute__((noreturn)) void _exit(int exit_code) {
  anet_device_write("__ANET_MICRO_RUNTIME_EXIT_CODE=");
  WriteUnsigned((uint32_t)exit_code);
  anet_device_write("__\n");
  WaitForTheConsoleToDrain();
  for (;;) {
    __WFI();
  }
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

/* Ends the run with its own exit code, so a fault is told apart from a failed test or from a
 * run that never ends. The frame is the one the processor stacked on entry: r0-r3, r12, lr, pc,
 * xpsr. */
__attribute__((noreturn, used)) static void StopOnFaultWithFrame(const uint32_t* frame) {
  anet_device_write("fault: the processor took an exception\n");
  WriteRegister("cfsr", SCB->CFSR);
  WriteRegister("hfsr", SCB->HFSR);
  WriteRegister("mmfar", SCB->MMFAR);
  WriteRegister("bfar", SCB->BFAR);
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

/* Initial stack pointer, reset, then NMI, HardFault, MemManage, BusFault and UsageFault, every
 * one of which ends the run with a message. The image enables no interrupt, so the table stops
 * there. */
__attribute__((section(".vectors"), used)) const VectorEntry anet_vector_table[] = {
    (VectorEntry)(uintptr_t)&__stack_top,
    Reset_Handler,
    StopOnFault,
    StopOnFault,
    StopOnFault,
    StopOnFault,
    StopOnFault,
};
