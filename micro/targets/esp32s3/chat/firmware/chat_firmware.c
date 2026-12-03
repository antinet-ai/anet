/* The ESP32-S3 chat firmware (specs/0113, ES3C-4 to ES3C-9): the chat link's service over the USB
 * serial and JTAG unit, with Antinet Codon in the chat_model flash partition, its core staged in
 * PSRAM, generation split over both cores, the device key built in, and the task watchdog bounding
 * every generation step. The image links no radio. Bytes outside frames, such as ESP-IDF's log
 * lines, reach the host on the same port and are skipped by its parser. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "anet_esp_require.h"
#include "anet_chat_boot.h"
#include "anet_chat_dual.h"
#include "anet_dialogue.h"
#include "chat_board.h"
#include "chat_link.h"
#if ANET_CHAT_DIAGNOSTICS
#include "chat_diagnostics.h"
#endif
#if ANET_CHAT_DISPLAY
#include "chat_screen.h"
#endif
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp32s3/rom/cache.h"
#include "esp_attr.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "link/service.h"

#define SERVICE_TASK_STACK_BYTES (16 * 1024)
/* PSRAM that must stay free once the model is staged, and the part of it kept back when the KV
 * cache is sized; a model whose core does not all fit leaves more free (the chat's margin). */
#define PSRAM_HEADROOM_BYTES (256u * 1024u)
#define PSRAM_SLACK_BYTES (64u * 1024u)
#define PSRAM_SPILL_RESERVE_BYTES (392u * 1024u)

// ESP-IDF's restart, which its panic handler also takes, turns the data cache off but leaves the
// cache's autoload on, and a restart resets only the CPUs. The next boot then enabled the cache with
// autoload still aimed at the PSRAM arena before PSRAM was mapped, and the board hung where not even
// a reset over USB reached it (found 2026-11-28 with a 1 ms watchdog bound, specs/0113 ES3C-7).
// The link option -Wl,--wrap=esp_restart_noos routes every restart through here first.
void __real_esp_restart_noos(void) __attribute__((noreturn));
void IRAM_ATTR __attribute__((noreturn)) __wrap_esp_restart_noos(void) {
  Cache_Disable_DCache_Autoload();
  __real_esp_restart_noos();
}

static anet_chat_boot_info staging_info;
static anet_chat_board board = {.chip = &staging_info};
static anet_chat_link_platform platform;
static anet_chat_link* service;
static StaticTask_t service_task;
static StackType_t service_stack[SERVICE_TASK_STACK_BYTES / sizeof(StackType_t)];

static int UsbRead(uint8_t* bytes, size_t capacity, TickType_t wait) {
  return usb_serial_jtag_read_bytes(bytes, capacity, wait);
}

static int UsbWrite(const uint8_t* bytes, size_t size, TickType_t wait) {
  const int written = usb_serial_jtag_write_bytes(bytes, size, wait);
  return written > 0 ? written : 0;
}

static int UsbConnected(void) { return usb_serial_jtag_is_connected() ? 1 : 0; }

#if ANET_CHAT_DISPLAY
static void WatchStepAndDraw(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_reset());
  anet_chat_screen_draw_if_due();
}
#endif

static int Stage(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t** history,
                 anet_chat_link_staging* staging, char* reason, size_t reason_size) {
  anet_chat_boot_info* staged = ((anet_chat_board*)context)->chip;
  // The board's kernels are the int8 KV cache and the ternary and 2-bit weights.
  if (model->h.kv_type != 1 || !model->need_q || !(model->need_lut || model->need_planes)) {
    snprintf(reason, reason_size, "this firmware runs int8-cache, 2-bit or ternary chat models");
    return 1;
  }
  const anet_chat_boot_cfg config = {.reserve = PSRAM_HEADROOM_BYTES + PSRAM_SLACK_BYTES,
                                     .core_reserve = PSRAM_SPILL_RESERVE_BYTES,
                                     .force_spill = 0};
  memset(staged, 0, sizeof(*staged));
  if (anet_chat_boot_stage(model, state, &config, staged, reason, reason_size) != 0) {
    return 1;
  }
  *history = heap_caps_malloc((size_t)state->seq_len * sizeof(uint16_t),
                              MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (*history == NULL) {
    anet_chat_boot_release(staged);
    snprintf(reason, reason_size, "no internal RAM for a %d-token history", state->seq_len);
    return 1;
  }
  const size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  if (psram_free < PSRAM_HEADROOM_BYTES) {
    heap_caps_free(*history);
    anet_chat_boot_release(staged);
    snprintf(reason, reason_size, "PSRAM left free is %u bytes, under %u", (unsigned)psram_free,
             (unsigned)PSRAM_HEADROOM_BYTES);
    return 1;
  }
  const int autoload = anet_chat_boot_autoload(staged, ANET_CHAT_PREFETCH);
  if (autoload != 0) {
    heap_caps_free(*history);
    anet_chat_boot_release(staged);
    snprintf(reason, reason_size, "the cache prefetch could not be set (code %d)", autoload);
    return 1;
  }
#if ANET_CHAT_DIAGNOSTICS
  anet_chat_diagnostics_run(model, state, staged);
#endif
  staging->moved_bytes = staged->plan.psram_bytes;
  staging->stored_bytes = staged->plan.flash_bytes;
  return 0;
}

static void Unstage(void* context, anet_chat_model* model, anet_chat_state* state,
                    uint16_t* history) {
  anet_chat_boot_info* staged = ((anet_chat_board*)context)->chip;
  (void)model;
  heap_caps_free(history);
  anet_chat_boot_release(staged);
  memset(state, 0, sizeof(*state));
}

#if ANET_CHAT_DISPLAY
static void DrawIfDue(int received) {
  (void)received;
  anet_chat_screen_draw_if_due();
}
#endif

static void ServeLink(void* unused) {
  (void)unused;
#if ANET_CHAT_DISPLAY
  // A change waiting to be drawn bounds the wait for the host, so the screen catches up between
  // replies too (specs/0121, SCR-3).
  anet_chat_board_serve(&board, service, anet_chat_screen_wait_ticks, DrawIfDue);
#else
  anet_chat_board_serve(&board, service, NULL, NULL);
#endif
}

void app_main(void) {
  usb_serial_jtag_driver_config_t driver = {.tx_buffer_size = 4096, .rx_buffer_size = 8192};
  ANET_ESP_REQUIRE(usb_serial_jtag_driver_install(&driver));
  usb_serial_jtag_vfs_use_driver();

  // Each generation step is bounded in milliseconds, set at build time (ES3C-7).
  const esp_task_wdt_config_t watchdog = {
      .timeout_ms = ANET_CHAT_STEP_BOUND_MS, .idle_core_mask = 0, .trigger_panic = true};
  ANET_ESP_REQUIRE(esp_task_wdt_reconfigure(&watchdog));

  board.transport = (anet_chat_board_transport){
      .read = UsbRead, .write = UsbWrite, .connected = UsbConnected};
  anet_chat_board_open(&board);

  // Generation runs on both cores: matrix rows, lookup tables and attention heads are split with
  // a worker pinned to core 1, which gives the same bits as one core.
  anet_chat_dual_init();
  anet_chat_matvec_hook = anet_chat_matvec_dual;
  anet_chat_lut_hook = anet_chat_lut_dual;
  anet_chat_attn_hook = anet_chat_attn_dual;

  const esp_reset_reason_t reset = esp_reset_reason();
  anet_chat_board_platform(&board, &platform);
  platform.stage = Stage;
  platform.unstage = Unstage;
#if ANET_CHAT_DISPLAY
  anet_chat_screen_start();
  platform.watch_step = WatchStepAndDraw;
  platform.observe = anet_chat_screen_observe;
  platform.screen_state = anet_chat_screen_state;
#endif
  platform.max_reply_tokens = ANET_DIALOGUE_MAX_NEW;
  platform.target_name = "esp32s3";
  platform.kernels_name = "anet-chat esp32s3 simd, two cores";
  platform.firmware_name = "anet-micro esp32s3 chat firmware (specs/0113)";
  platform.reset_reason = (uint32_t)reset;
  platform.reset_was_watchdog =
      (reset == ESP_RST_TASK_WDT || reset == ESP_RST_INT_WDT || reset == ESP_RST_WDT) ? 1 : 0;

  // The service's frame buffer is large and not speed-critical, so it lives in PSRAM; it is taken
  // before the model is staged, which sizes itself from the PSRAM left.
  void* storage = heap_caps_aligned_alloc(16, anet_chat_link_size(), MALLOC_CAP_SPIRAM);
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
