/* The NUCLEO-F401RE's link firmware (specs/0133, BDG-1 to BDG-6): the link's service on USART2,
 * its two model slots and two state copies in flash sectors, its arena in the RAM the service
 * leaves, the device key built in, and the independent watchdog bounding each model run. Models
 * are read in place from their slot's sector. Bytes outside frames, such as the runtime's log
 * lines, reach the host on the same port and are skipped by its parser. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "board.h"
#include "link/frames.h"
#include "link/service.h"
#include "stm32f4xx.h"

extern const uint8_t anet_device_key[];
extern const size_t anet_device_key_size;

/* Sector 0 and sectors 3 to 5 hold the image (stm32f401re_link.ld); sectors 1 and 2 hold the
 * state copies and sectors 6 and 7 the slots (BDG-1). */
#define STATE_SECTOR_FIRST 1
#define SLOT_SECTOR_FIRST 6
#define SLOT_BYTES (128u * 1024u)
static uint8_t* const kStateCopies[2] = {(uint8_t*)0x08004000u, (uint8_t*)0x08008000u};
static uint8_t* const kSlots[ANET_MICRO_SLOT_COUNT] = {(uint8_t*)0x08040000u,
                                                       (uint8_t*)0x08060000u};

#define FLASH_KEY_FIRST 0x45670123u
#define FLASH_KEY_SECOND 0xCDEF89ABu
#define FLASH_ERRORS \
  (FLASH_SR_OPERR | FLASH_SR_WRPERR | FLASH_SR_PGAERR | FLASH_SR_PGPERR | FLASH_SR_PGSERR)

#define RECEIVE_RING_BYTES 2048u
#define FEED_CHUNK_BYTES 256u
#define CORE_CLOCK_HZ 84000000u

/* About 33 s: the 32 kHz internal oscillator divided by 256, counted down from 4095. The
 * oscillator may run between 17 and 47 kHz, so the bound lies between about 22 and 62 s. */
#define WATCHDOG_PRESCALER_256 6u
#define WATCHDOG_RELOAD 0xFFFu

static anet_micro_device_platform platform;
static anet_micro_device_service* service;
static __attribute__((aligned(16))) uint8_t service_storage[ANET_MICRO_STM32F401_SERVICE_BYTES];
static __attribute__((aligned(16))) uint8_t answer[ANET_MICRO_LINK_MAX_FRAME];
static __attribute__((aligned(16))) uint8_t arena[ANET_MICRO_STM32F401_ARENA_BYTES];

/* Filled by the receive interrupt, emptied by the main loop; each side moves only its own index. */
static volatile uint8_t receive_ring[RECEIVE_RING_BYTES];
static volatile uint32_t receive_head;
static volatile uint32_t receive_tail;

/* An overrun, framing or noise error raises the interrupt too and is cleared only by reading the
 * status and then the data register, so every such state is read out; a byte that came with an
 * error is dropped and its frame fails its CRC. */
void USART2_IRQHandler(void) {
  for (;;) {
    const uint32_t status = USART2->SR;
    if ((status & (USART_SR_RXNE | USART_SR_ORE | USART_SR_FE | USART_SR_NE)) == 0) {
      return;
    }
    const uint8_t byte = (uint8_t)USART2->DR;
    if ((status & USART_SR_RXNE) == 0 || (status & (USART_SR_FE | USART_SR_NE)) != 0) {
      continue;
    }
    const uint32_t next = (receive_head + 1u) % RECEIVE_RING_BYTES;
    /* A full ring drops the byte; the frame it belonged to then fails its CRC and the host is
     * answered with an error, so nothing is taken from a damaged frame. */
    if (next != receive_tail) {
      receive_ring[receive_head] = byte;
      receive_head = next;
    }
  }
}

static size_t TakeReceivedBytes(uint8_t* bytes, size_t capacity) {
  size_t count = 0;
  while (count < capacity && receive_tail != receive_head) {
    bytes[count++] = receive_ring[receive_tail];
    receive_tail = (receive_tail + 1u) % RECEIVE_RING_BYTES;
  }
  return count;
}

static void RefreshTheWatchdog(void) { IWDG->KR = 0xAAAAu; }

/* Starting the watchdog starts its oscillator, and the prescaler and reload take effect only on
 * that clock, so the start comes first and the wait for the update after it (RM0368 19.3.2). */
static void StartTheWatchdog(void) {
  IWDG->KR = 0xCCCCu;
  IWDG->KR = 0x5555u;
  IWDG->PR = WATCHDOG_PRESCALER_256;
  IWDG->RLR = WATCHDOG_RELOAD;
  while ((IWDG->SR & (IWDG_SR_PVU | IWDG_SR_RVU)) != 0) {
  }
  RefreshTheWatchdog();
}

/* The ART accelerator caches flash; after an erase or a write its caches may hold old bytes. */
static void ResetTheFlashCaches(void) {
  const uint32_t enabled = FLASH->ACR & (FLASH_ACR_ICEN | FLASH_ACR_DCEN);
  FLASH->ACR &= ~(FLASH_ACR_ICEN | FLASH_ACR_DCEN);
  FLASH->ACR |= FLASH_ACR_ICRST | FLASH_ACR_DCRST;
  FLASH->ACR &= ~(FLASH_ACR_ICRST | FLASH_ACR_DCRST);
  FLASH->ACR |= enabled;
}

static int WaitForTheFlash(void) {
  while ((FLASH->SR & FLASH_SR_BSY) != 0) {
  }
  const uint32_t errors = FLASH->SR & FLASH_ERRORS;
  FLASH->SR = errors | FLASH_SR_EOP;
  return errors == 0 ? 0 : 1;
}

static void UnlockTheFlash(void) {
  if ((FLASH->CR & FLASH_CR_LOCK) != 0) {
    FLASH->KEYR = FLASH_KEY_FIRST;
    FLASH->KEYR = FLASH_KEY_SECOND;
  }
}

static void LockTheFlash(void) { FLASH->CR |= FLASH_CR_LOCK; }

/* Erases one sector with 32-bit parallelism (3.3 V). The CPU stalls while the single bank is
 * busy; the host waits for each answer, so no byte arrives meanwhile. */
static int EraseSector(uint32_t sector) {
  UnlockTheFlash();
  int status = WaitForTheFlash();
  if (status == 0) {
    FLASH->CR = FLASH_CR_PSIZE_1 | FLASH_CR_SER | (sector << FLASH_CR_SNB_Pos);
    FLASH->CR |= FLASH_CR_STRT;
    status = WaitForTheFlash();
  }
  FLASH->CR = 0;
  LockTheFlash();
  ResetTheFlashCaches();
  return status;
}

/* Programs bytes 32 bits at a time from a word-aligned offset; a short last word is padded with
 * the erased value, which leaves those bytes erased. Then reads the bytes back through their
 * address (BDG-5). */
static int ProgramAndCheck(uint8_t* base, size_t offset, const uint8_t* data, size_t size) {
  if (offset % 4u != 0) {
    return 1;
  }
  UnlockTheFlash();
  int status = WaitForTheFlash();
  if (status == 0) {
    FLASH->CR = FLASH_CR_PSIZE_1 | FLASH_CR_PG;
    for (size_t done = 0; done < size && status == 0; done += 4u) {
      uint8_t word_bytes[4] = {0xFF, 0xFF, 0xFF, 0xFF};
      const size_t count = size - done < 4u ? size - done : 4u;
      memcpy(word_bytes, data + done, count);
      uint32_t word;
      memcpy(&word, word_bytes, sizeof(word));
      *(volatile uint32_t*)(void*)(base + offset + done) = word;
      __DSB();
      status = WaitForTheFlash();
    }
  }
  FLASH->CR = 0;
  LockTheFlash();
  ResetTheFlashCaches();
  if (status == 0 && memcmp(base + offset, data, size) != 0) {
    status = 1;
  }
  return status;
}

static int SlotErase(void* context, int slot, size_t size) {
  (void)context;
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || size > SLOT_BYTES) {
    return 1;
  }
  return EraseSector((uint32_t)(SLOT_SECTOR_FIRST + slot));
}

static int SlotWrite(void* context, int slot, size_t offset, const uint8_t* data, size_t size) {
  (void)context;
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || offset > SLOT_BYTES ||
      size > SLOT_BYTES - offset) {
    return 1;
  }
  return ProgramAndCheck(kSlots[slot], offset, data, size);
}

static const uint8_t* SlotView(void* context, int slot, size_t size) {
  (void)context;
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || size > SLOT_BYTES) {
    return NULL;
  }
  return kSlots[slot];
}

static int StateRead(void* context, int copy, uint8_t* bytes) {
  (void)context;
  if (copy < 0 || copy > 1) {
    return 1;
  }
  memcpy(bytes, kStateCopies[copy], ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}

static int StateWrite(void* context, int copy, const uint8_t* bytes) {
  (void)context;
  if (copy < 0 || copy > 1 || EraseSector((uint32_t)(STATE_SECTOR_FIRST + copy)) != 0) {
    return 1;
  }
  return ProgramAndCheck(kStateCopies[copy], 0, bytes, ANET_MICRO_STATE_COPY_BYTES);
}

/* The cycle counter wraps every 51 s at 84 MHz; the wraps seen between calls are counted, so a
 * duration the service measures between two close calls is right. */
static uint64_t NowMicroseconds(void* context) {
  (void)context;
  static uint32_t last_cycles;
  static uint64_t wrapped_cycles;
  const uint32_t cycles = DWT->CYCCNT;
  if (cycles < last_cycles) {
    wrapped_cycles += (uint64_t)1 << 32;
  }
  last_cycles = cycles;
  return (wrapped_cycles + cycles) / (CORE_CLOCK_HZ / 1000000u);
}

/* The watchdog cannot be stopped once started, so a run is bounded by refreshing it as the run
 * begins and again as it ends (BDG-6). */
static void WatchBegin(void* context) {
  (void)context;
  RefreshTheWatchdog();
}

static void WatchEnd(void* context) {
  (void)context;
  RefreshTheWatchdog();
}

static void StartTheCycleCounter(void) {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static void ReceiveThroughTheInterrupt(void) {
  USART2->CR1 |= USART_CR1_RXNEIE;
  NVIC_SetPriority(USART2_IRQn, 0);
  NVIC_EnableIRQ(USART2_IRQn);
}

/* The start cannot be answered over the link when it fails, so it says why on the console as
 * text, which the host shows as the board's log, and restarts. */
__attribute__((noreturn)) static void RestartBecause(const char* reason) {
  anet_device_write("anet-micro link firmware: ");
  anet_device_write(reason);
  anet_device_write("\n");
  anet_board_wait_for_the_console_to_drain();
  NVIC_SystemReset();
}

void anet_board_run(void) {
  anet_device_write("anet-micro link firmware: starting\n");
  const uint32_t reset_flags = RCC->CSR;
  RCC->CSR |= RCC_CSR_RMVF;
  StartTheWatchdog();
  StartTheCycleCounter();
  if (anet_device_key_size != ANET_MICRO_DEVICE_KEY_BYTES) {
    RestartBecause("the built-in device key is not 32 bytes");
  }
  if (anet_micro_device_service_size() > sizeof(service_storage)) {
    RestartBecause("the service needs more storage than the image reserves");
  }
  platform.context = NULL;
  platform.slot_capacity = SLOT_BYTES;
  platform.slot_erase = SlotErase;
  platform.slot_write = SlotWrite;
  platform.slot_view = SlotView;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = NowMicroseconds;
  platform.watch_begin = WatchBegin;
  platform.watch_end = WatchEnd;
  platform.internal_arena = arena;
  platform.internal_arena_size = sizeof(arena);
  platform.external_arena = NULL;
  platform.external_arena_size = 0;
  memcpy(platform.device_key, anet_device_key, ANET_MICRO_DEVICE_KEY_BYTES);
  platform.target_name = "stm32f401-nucleo";
  platform.kernels_name = "cmsis_nn";
  platform.firmware_name = "anet-micro stm32f401 link firmware (specs/0133)";
  /* The reset flags of RCC_CSR, bits 25 to 31 (BOR, pin, power-on, software, independent
   * watchdog, window watchdog, low power), shifted down. */
  platform.reset_reason = reset_flags >> 24;
  platform.reset_was_watchdog = (reset_flags & (RCC_CSR_IWDGRSTF | RCC_CSR_WWDGRSTF)) != 0 ? 1 : 0;
  service = anet_micro_device_service_start(service_storage, &platform);
  if (service == NULL) {
    RestartBecause("the link service did not start");
  }
  ReceiveThroughTheInterrupt();
  /* Text outside frames is the board's log, which the host keeps apart from its answers. */
  anet_device_write("anet-micro link firmware: serving\n");
  static uint8_t received[FEED_CHUNK_BYTES];
  for (;;) {
    RefreshTheWatchdog();
    const size_t count = TakeReceivedBytes(received, sizeof(received));
    size_t offset = 0;
    while (offset < count) {
      size_t consumed = 0;
      size_t answer_size = 0;
      anet_micro_device_service_feed(service, received + offset, count - offset, &consumed,
                                     answer, sizeof(answer), &answer_size);
      offset += consumed;
      if (answer_size > 0) {
        anet_device_write_bytes(answer, answer_size);
      }
      RefreshTheWatchdog();
    }
  }
}

/* A fault restarts the board; the next start serves the active slot only if it verifies. */
void anet_board_stop_on_fault(void) {
  anet_board_wait_for_the_console_to_drain();
  NVIC_SystemReset();
}

/* Reached only from the heap trap (MIC-15), which has already said which entry was called. */
__attribute__((noreturn)) void _exit(int exit_code) {
  (void)exit_code;
  anet_board_wait_for_the_console_to_drain();
  NVIC_SystemReset();
}
