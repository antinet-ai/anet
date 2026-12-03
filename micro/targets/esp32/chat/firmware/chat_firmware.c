/* The original ESP32's chat firmware (specs/0122, E32-3, E32-5, E32-8, E32-11): the chat link's
 * service over UART0, which the board's USB bridge carries, with the chat model read in place from
 * the chat_model flash partition, the KV cache and activations in internal RAM sized at load, the
 * device key built in, and the task watchdog bounding every generation step. The chip has no PSRAM,
 * so nothing is staged. The image links no radio. With the board's screen built in, the board
 * writes stories on its own whenever the host is quiet (specs/0124), and with speech built in it
 * reads them aloud (specs/0125). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "anet_esp_require.h"
#include "anet_dialogue.h"
#include "chat_board.h"
#include "chat_link.h"
#if ANET_CHAT_DISPLAY
#include "chat_screen.h"
#endif
#if ANET_CHAT_SPEECH
#include "speech_board.h"
#endif
#include "driver/uart.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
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
/* The shortest context the firmware serves (E32-8): a story opening and a full reply. */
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
/* How long the host and the last story leave the board quiet before it writes the next story. */
#define STORY_PAUSE_US (8 * 1000000LL)

/* The openings whose stories match the host build's (specs/0122 E32-9), one per line. */
extern const uint8_t anet_story_openings[];
extern const size_t anet_story_openings_size;

static int64_t quiet_since_us;
static size_t next_opening_offset;
/* A story that failed in the model ends the stories written alone until a restart (ALN-5). */
static bool stories_stopped;

static void WatchStepAndDraw(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_reset());
  anet_chat_screen_draw_if_due();
#if ANET_CHAT_SPEECH
  // The story waits for the voice between steps, so the screen and the speaker keep together
  // (specs/0125, SPK-5).
  while (anet_speech_board_behind()) {
    vTaskDelay(pdMS_TO_TICKS(20));
    ANET_ESP_REQUIRE(esp_task_wdt_reset());
    anet_chat_screen_draw_if_due();
  }
#endif
}

/* The screen hears every event and, with speech built in, so does the voice. */
static void ObserveStory(void* context, const anet_chat_link_event* event) {
  anet_chat_screen_observe(context, event);
#if ANET_CHAT_SPEECH
  anet_speech_board_observe(event);
#endif
}

/* Text is still being read aloud, so the next story waits. */
static bool StillSpeaking(void) {
#if ANET_CHAT_SPEECH
  return anet_speech_board_busy();
#else
  return false;
#endif
}

/* The host has sent bytes the serve loop has not read yet; they are left where they are. */
static int HostTalking(void* context) {
  (void)context;
  size_t buffered = 0;
  ANET_ESP_REQUIRE(uart_get_buffered_data_len(LINK_UART, &buffered));
  return buffered > 0 ? 1 : 0;
}

/* The next non-empty line of the openings, in turn, starting over after the last. */
static void NextOpening(const char** text, size_t* size) {
  for (size_t looked = 0; looked <= anet_story_openings_size; ++looked) {
    if (next_opening_offset >= anet_story_openings_size) {
      next_opening_offset = 0;
    }
    const char* start = (const char*)anet_story_openings + next_opening_offset;
    const size_t left = anet_story_openings_size - next_opening_offset;
    const char* end = memchr(start, '\n', left);
    const size_t length = end != NULL ? (size_t)(end - start) : left;
    next_opening_offset += length + 1;
    if (length > 0) {
      *text = start;
      *size = length;
      return;
    }
  }
  ANET_ESP_REQUIRE(ESP_ERR_INVALID_STATE);
}

static void WriteStoryAlone(void) {
  const char* opening = NULL;
  size_t opening_size = 0;
  NextOpening(&opening, &opening_size);
  anet_chat_link_alone_story story;
  const anet_chat_link_alone_result result =
      anet_chat_link_write_alone(service, opening, opening_size, HostTalking, NULL, &story);
  // No model served, or one that chats: nothing is written, and the service's information record
  // already says why (ALN-4).
  if (result == ANET_CHAT_LINK_ALONE_BAD_REQUEST || result == ANET_CHAT_LINK_ALONE_FAILED) {
    stories_stopped = true;
    anet_chat_screen_note_abnormal("stories stopped");
  }
  anet_chat_screen_draw_if_due();
}

/* The host's bytes keep the board quiet; once neither the host nor a story has run for
 * STORY_PAUSE_US, the next story is written (ALN-1). */
static void AfterRead(int received) {
  anet_chat_screen_draw_if_due();
  if (received > 0 || StillSpeaking()) {
    quiet_since_us = esp_timer_get_time();
    return;
  }
  if (stories_stopped || esp_timer_get_time() - quiet_since_us < STORY_PAUSE_US) {
    return;
  }
  WriteStoryAlone();
  quiet_since_us = esp_timer_get_time();
}

/* The wait for the host ends when the screen has a change due or the next story is. */
static TickType_t WaitTicks(void) {
  const TickType_t screen_wait = anet_chat_screen_wait_ticks();
  if (stories_stopped) {
    return screen_wait;
  }
  if (StillSpeaking()) {
    const TickType_t speech_wait = pdMS_TO_TICKS(100);
    return speech_wait < screen_wait ? speech_wait : screen_wait;
  }
  const int64_t remaining_us = STORY_PAUSE_US - (esp_timer_get_time() - quiet_since_us);
  const TickType_t story_wait = remaining_us <= 0 ? 0 : pdMS_TO_TICKS(remaining_us / 1000) + 1;
  return story_wait < screen_wait ? story_wait : screen_wait;
}
#endif

static void ServeLink(void* unused) {
  (void)unused;
#if ANET_CHAT_DISPLAY
  // A change waiting to be drawn or the next story bounds the wait for the host (specs/0121,
  // SCR-3; specs/0124).
  anet_chat_board_serve(&board, service, WaitTicks, AfterRead);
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
#if ANET_CHAT_SPEECH
  anet_speech_board_start();
#endif
  platform.watch_step = WatchStepAndDraw;
  platform.observe = ObserveStory;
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
