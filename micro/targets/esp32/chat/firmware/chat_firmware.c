/* The original ESP32's chat firmware (specs/0122, E32-3, E32-5, E32-8, E32-11): the chat link's
 * service over UART0, which the board's USB bridge carries, with the chat model read in place from
 * the chat_model flash partition, the KV cache and activations in internal RAM sized at load, the
 * device key built in, and the task watchdog bounding every generation step. The chip has no PSRAM,
 * so nothing is staged. The image links no radio. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "anet_esp_require.h"
#include "anet_dialogue.h"
#include "chat_board.h"
#include "chat_link.h"
#if ANET_CHAT_DISPLAY
#include "chat_screen.h"
#endif
#include "driver/uart.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"

#define LINK_UART UART_NUM_0
#define LINK_BAUD 115200
#define LINK_TX_PIN 1
#define LINK_RX_PIN 3
#define UART_RECEIVE_BUFFER_BYTES 8192
#define UART_SEND_BUFFER_BYTES 4096
#define SERVICE_TASK_STACK_BYTES (16 * 1024)
/* Internal RAM left free once the context is sized: the link's sends, the UART driver's queue,
 * the watchdog and ESP-IDF's own allocations. */
#define RAM_RESERVE_BYTES (24u * 1024u)
/* The shortest context the firmware serves (E32-8): a prompt and its reply. */
#define MIN_CONTEXT_TOKENS 256
#define CONTEXT_STEP_TOKENS 16

static anet_chat_board board;
static anet_chat_link_platform platform;
static anet_chat_link* service;
static StaticTask_t service_task;
static StackType_t service_stack[SERVICE_TASK_STACK_BYTES / sizeof(StackType_t)];

// uart_read_bytes waits until it has every byte asked for, so the first byte is waited for alone
// and the rest are what has already arrived; a short request is served as soon as it is in.
static int UartRead(uint8_t* bytes, size_t capacity, TickType_t wait) {
  if (capacity == 0 || uart_read_bytes(LINK_UART, bytes, 1, wait) != 1) {
    return 0;
  }
  size_t buffered = 0;
  ANET_ESP_REQUIRE(uart_get_buffered_data_len(LINK_UART, &buffered));
  const size_t more = buffered < capacity - 1 ? buffered : capacity - 1;
  const int count = more > 0 ? uart_read_bytes(LINK_UART, bytes + 1, (uint32_t)more, 0) : 0;
  return 1 + (count > 0 ? count : 0);
}

/* The UART drains at its baud rate whether or not a host reads, so a write only waits for room. */
static int UartWrite(const uint8_t* bytes, size_t size, TickType_t wait) {
  (void)wait;
  const int count = uart_write_bytes(LINK_UART, bytes, size);
  return count > 0 ? count : 0;
}

static int UartConnected(void) { return 1; }

/* The bytes one context of seq_len tokens takes: the runtime's state and the token history. */
static size_t ContextBytes(const anet_chat_model* model, int seq_len) {
  return anet_chat_state_bytes(model, seq_len) + (size_t)seq_len * sizeof(uint16_t);
}

static int Stage(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t** history,
                 anet_chat_link_staging* staging, char* reason, size_t reason_size) {
  (void)context;
  // The chip runs the portable kernels over F32 or int8 weights read from flash; the 2-bit and
  // ternary tables and an f32 KV cache would not fit its RAM.
  if (model->h.kv_type != 1 || model->need_lut || model->need_planes) {
    snprintf(reason, reason_size, "this firmware runs int8-cache chat models with F32 or int8 weights");
    return 1;
  }
  // The internal RAM is several separate regions, so a context whose total fits may still find no
  // region for one of its buffers: the longest context that the heap actually gives is taken,
  // stepping down from the model's own, with RAM_RESERVE_BYTES left free beside it.
  const size_t free_bytes = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  const size_t usable = free_bytes > RAM_RESERVE_BYTES ? free_bytes - RAM_RESERVE_BYTES : 0;
  for (int seq_len = model->h.seq_len; seq_len >= MIN_CONTEXT_TOKENS; seq_len -= CONTEXT_STEP_TOKENS) {
    if (ContextBytes(model, seq_len) > usable || anet_chat_state_alloc(state, model, seq_len) != 0) {
      continue;
    }
    *history = malloc((size_t)seq_len * sizeof(uint16_t));
    if (*history == NULL) {
      anet_chat_state_free(state);
      continue;
    }
    staging->moved_bytes = 0;
    staging->stored_bytes = model->h.payload_off + model->h.payload_len;
    return 0;
  }
  snprintf(reason, reason_size,
           "%u bytes of RAM free (largest block %u) hold no %d-token context (%u bytes)",
           (unsigned)free_bytes,
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           MIN_CONTEXT_TOKENS, (unsigned)ContextBytes(model, MIN_CONTEXT_TOKENS));
  return 1;
}

static void Unstage(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t* history) {
  (void)context;
  (void)model;
  free(history);
  anet_chat_state_free(state);
}

#if ANET_CHAT_DISPLAY
static void WatchStepAndDraw(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_reset());
  anet_chat_screen_draw_if_due();
}

static void DrawIfDue(int received) {
  (void)received;
  anet_chat_screen_draw_if_due();
}
#endif

static void ServeLink(void* unused) {
  (void)unused;
#if ANET_CHAT_DISPLAY
  anet_chat_board_serve(&board, service, anet_chat_screen_wait_ticks, DrawIfDue);
#else
  anet_chat_board_serve(&board, service, NULL, NULL);
#endif
}

void app_main(void) {
  const uart_config_t uart = {
      .baud_rate = LINK_BAUD,
      .data_bits = UART_DATA_8_BITS,
      .parity = UART_PARITY_DISABLE,
      .stop_bits = UART_STOP_BITS_1,
      .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
      .source_clk = UART_SCLK_DEFAULT,
  };
  ANET_ESP_REQUIRE(uart_driver_install(LINK_UART, UART_RECEIVE_BUFFER_BYTES, UART_SEND_BUFFER_BYTES, 0,
                                      NULL, 0));
  ANET_ESP_REQUIRE(uart_param_config(LINK_UART, &uart));
  // With no console, nothing else routes UART0 to the pins the board's USB bridge is wired to.
  ANET_ESP_REQUIRE(uart_set_pin(LINK_UART, LINK_TX_PIN, LINK_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

  // Each generation step is bounded in milliseconds, set at build time.
  const esp_task_wdt_config_t watchdog = {
      .timeout_ms = ANET_CHAT_STEP_BOUND_MS, .idle_core_mask = 0, .trigger_panic = true};
  ANET_ESP_REQUIRE(esp_task_wdt_reconfigure(&watchdog));

  board.transport =
      (anet_chat_board_transport){.read = UartRead, .write = UartWrite, .connected = UartConnected};
  anet_chat_board_open(&board);

  const esp_reset_reason_t reset = esp_reset_reason();
  anet_chat_board_platform(&board, &platform);
  platform.stage = Stage;
  platform.unstage = Unstage;
#if ANET_CHAT_DISPLAY
  // The screen's buffers are taken before the model is loaded, which sizes its context from the
  // RAM left (specs/0123).
  anet_chat_screen_start();
  platform.watch_step = WatchStepAndDraw;
  platform.observe = anet_chat_screen_observe;
  platform.screen_state = anet_chat_screen_state;
#endif
  platform.max_reply_tokens = ANET_DIALOGUE_MAX_NEW;
  platform.target_name = "esp32";
  platform.kernels_name = "anet-chat esp32 portable, one core";
  platform.firmware_name = "anet-micro esp32 chat firmware (specs/0122)";
  platform.reset_reason = (uint32_t)reset;
  platform.reset_was_watchdog =
      (reset == ESP_RST_TASK_WDT || reset == ESP_RST_INT_WDT || reset == ESP_RST_WDT) ? 1 : 0;

  // The service's buffers are taken before the model is loaded, which sizes its context from the
  // RAM left.
  void* storage = heap_caps_aligned_alloc(16, anet_chat_link_size(), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (storage == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
  service = anet_chat_link_start(storage, &platform);
  if (service == NULL) {
    ANET_ESP_REQUIRE(ESP_FAIL);
  }
  xTaskCreateStaticPinnedToCore(ServeLink, "anet_chat_link", SERVICE_TASK_STACK_BYTES, NULL,
                                ANET_CHAT_SERVICE_PRIORITY, service_stack, &service_task, 0);
}
