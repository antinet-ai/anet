/* The ESP32-S3 chat firmware (specs/0113, ES3C-4 to ES3C-9): the chat link's service over the USB
 * serial and JTAG unit, with Antinet Codon in the chat_model flash partition, its core staged in
 * PSRAM, generation split over both cores, the device key built in, and the task watchdog bounding
 * every generation step. The image links no radio. Bytes outside frames, such as ESP-IDF's log
 * lines, reach the host on the same port and are skipped by its parser. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "anet_chat_boot.h"
#include "anet_chat_dual.h"
#include "anet_dialogue.h"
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
#include "esp_partition.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "link/service.h"

#define MODEL_SUBTYPE 0x42
#define STATE_SUBTYPE 0x40
#define ERASE_BLOCK_BYTES (64 * 1024)
#define MMAP_PAGE_BYTES (64 * 1024)
#define SERVICE_TASK_STACK_BYTES (16 * 1024)
#define READ_CHUNK_BYTES 512
#define SEND_CHUNK_BYTES 256
/* A host that reads nothing for this long is gone, and the reply stops. */
#define SEND_PATIENCE_US 10000000
/* PSRAM that must stay free once the model is staged, and the part of it kept back when the KV
 * cache is sized; a model whose core does not all fit leaves more free (the chat's margin). */
#define PSRAM_HEADROOM_BYTES (256u * 1024u)
#define PSRAM_SLACK_BYTES (64u * 1024u)
#define PSRAM_SPILL_RESERVE_BYTES (392u * 1024u)

extern const uint8_t anet_device_key[];
extern const size_t anet_device_key_size;

typedef struct {
  const esp_partition_t* model;
  const esp_partition_t* state;
  const void* view;
  size_t view_size;
  esp_partition_mmap_handle_t view_handle;
  size_t erased_bytes;
  anet_chat_boot_info staging;
  int send_gave_up;
} Board;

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

static Board board;
static anet_chat_link_platform platform;
static anet_chat_link* service;
static StaticTask_t service_task;
static StackType_t service_stack[SERVICE_TASK_STACK_BYTES / sizeof(StackType_t)];

static size_t RoundUp(size_t size, size_t unit) { return (size + unit - 1) / unit * unit; }

static void DropView(void* context) {
  Board* chat_board = context;
  if (chat_board->view != NULL) {
    esp_partition_munmap(chat_board->view_handle);
    chat_board->view = NULL;
    chat_board->view_size = 0;
  }
}

static int BeginWrite(void* context) {
  Board* chat_board = context;
  DropView(context);
  chat_board->erased_bytes = 0;
  return 0;
}

// The partition is erased a block ahead of the bytes written, so each upload request stays short
// instead of one request erasing the whole 14 MB partition.
static int Write(void* context, size_t offset, const uint8_t* data, size_t size) {
  Board* chat_board = context;
  const size_t end = offset + size;
  if (offset > chat_board->model->size || size > chat_board->model->size - offset) {
    return 1;
  }
  if (end > chat_board->erased_bytes) {
    size_t erase_end = RoundUp(end, ERASE_BLOCK_BYTES);
    if (erase_end > chat_board->model->size) {
      erase_end = chat_board->model->size;
    }
    if (esp_partition_erase_range(chat_board->model, chat_board->erased_bytes,
                                  erase_end - chat_board->erased_bytes) != ESP_OK) {
      return 1;
    }
    chat_board->erased_bytes = erase_end;
  }
  return esp_partition_write(chat_board->model, offset, data, size) == ESP_OK ? 0 : 1;
}

static const uint8_t* View(void* context, size_t size) {
  Board* chat_board = context;
  const size_t mapped = RoundUp(size, MMAP_PAGE_BYTES);
  if (mapped > chat_board->model->size) {
    return NULL;
  }
  if (chat_board->view != NULL && chat_board->view_size >= mapped) {
    return chat_board->view;
  }
  DropView(context);
  if (esp_partition_mmap(chat_board->model, 0, mapped, ESP_PARTITION_MMAP_DATA, &chat_board->view,
                         &chat_board->view_handle) != ESP_OK) {
    chat_board->view = NULL;
    return NULL;
  }
  chat_board->view_size = mapped;
  return chat_board->view;
}

static int StateRead(void* context, int copy, uint8_t* bytes) {
  Board* chat_board = context;
  return esp_partition_read(chat_board->state, (size_t)copy * ANET_MICRO_STATE_COPY_BYTES, bytes,
                            ANET_MICRO_STATE_COPY_BYTES) == ESP_OK
             ? 0
             : 1;
}

static int StateWrite(void* context, int copy, const uint8_t* bytes) {
  Board* chat_board = context;
  const size_t offset = (size_t)copy * ANET_MICRO_STATE_COPY_BYTES;
  if (esp_partition_erase_range(chat_board->state, offset, ANET_MICRO_STATE_COPY_BYTES) != ESP_OK) {
    return 1;
  }
  return esp_partition_write(chat_board->state, offset, bytes, ANET_MICRO_STATE_COPY_BYTES) ==
                 ESP_OK
             ? 0
             : 1;
}

static uint64_t NowMicroseconds(void* context) {
  (void)context;
  return (uint64_t)esp_timer_get_time();
}

// The service task is watched only while a reply is generated, so an upload's flash writes and
// a model's verification at load are not mistaken for a step that never ends.
static void WatchBegin(void* context) {
  (void)context;
  ESP_ERROR_CHECK(esp_task_wdt_add(NULL));
}

static void WatchStep(void* context) {
  (void)context;
  ESP_ERROR_CHECK(esp_task_wdt_reset());
#if ANET_CHAT_DISPLAY
  anet_chat_screen_draw_if_due();
#endif
}

static void WatchEnd(void* context) {
  (void)context;
  ESP_ERROR_CHECK(esp_task_wdt_delete(NULL));
}

// Sends without dropping bytes while the host reads: a full buffer stalls generation, and only a
// host that is unplugged or has read nothing for SEND_PATIENCE_US is given up on.
static int Send(void* context, const uint8_t* frame, size_t size) {
  Board* chat_board = context;
  while (size > 0) {
    const size_t chunk = size < SEND_CHUNK_BYTES ? size : SEND_CHUNK_BYTES;
    int sent = usb_serial_jtag_write_bytes(frame, chunk, 0) > 0;
    if (!sent && !chat_board->send_gave_up) {
      const int64_t started = esp_timer_get_time();
      while (!sent && usb_serial_jtag_is_connected() &&
             esp_timer_get_time() - started < SEND_PATIENCE_US) {
        sent = usb_serial_jtag_write_bytes(frame, chunk, pdMS_TO_TICKS(20)) > 0;
      }
    }
    if (!sent) {
      chat_board->send_gave_up = 1;
      return 1;
    }
    chat_board->send_gave_up = 0;
    frame += chunk;
    size -= chunk;
  }
  return 0;
}

static int StopRequested(void* context) {
  (void)context;
  uint8_t received[64];
  int stop = 0;
  while (usb_serial_jtag_read_bytes(received, sizeof(received), 0) > 0) {
    stop = 1;
  }
  return stop;
}

static int Stage(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t** history,
                 anet_chat_link_staging* staging, char* reason, size_t reason_size) {
  Board* chat_board = context;
  // The board's kernels are the int8 KV cache and the ternary and 2-bit weights.
  if (model->h.kv_type != 1 || !model->need_q || !(model->need_lut || model->need_planes)) {
    snprintf(reason, reason_size, "this firmware runs int8-cache, 2-bit or ternary chat models");
    return 1;
  }
  const anet_chat_boot_cfg config = {.reserve = PSRAM_HEADROOM_BYTES + PSRAM_SLACK_BYTES,
                                     .core_reserve = PSRAM_SPILL_RESERVE_BYTES,
                                     .force_spill = 0};
  memset(&chat_board->staging, 0, sizeof(chat_board->staging));
  if (anet_chat_boot_stage(model, state, &config, &chat_board->staging, reason, reason_size) != 0) {
    return 1;
  }
  *history = heap_caps_malloc((size_t)state->seq_len * sizeof(uint16_t),
                              MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (*history == NULL) {
    anet_chat_boot_release(&chat_board->staging);
    snprintf(reason, reason_size, "no internal RAM for a %d-token history", state->seq_len);
    return 1;
  }
  const size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  if (psram_free < PSRAM_HEADROOM_BYTES) {
    heap_caps_free(*history);
    anet_chat_boot_release(&chat_board->staging);
    snprintf(reason, reason_size, "PSRAM left free is %u bytes, under %u", (unsigned)psram_free,
             (unsigned)PSRAM_HEADROOM_BYTES);
    return 1;
  }
  const int autoload = anet_chat_boot_autoload(&chat_board->staging, ANET_CHAT_PREFETCH);
  if (autoload != 0) {
    heap_caps_free(*history);
    anet_chat_boot_release(&chat_board->staging);
    snprintf(reason, reason_size, "the cache prefetch could not be set (code %d)", autoload);
    return 1;
  }
#if ANET_CHAT_DIAGNOSTICS
  anet_chat_diagnostics_run(model, state, &chat_board->staging);
#endif
  staging->moved_bytes = chat_board->staging.plan.psram_bytes;
  staging->stored_bytes = chat_board->staging.plan.flash_bytes;
  return 0;
}

static void Unstage(void* context, anet_chat_model* model, anet_chat_state* state,
                    uint16_t* history) {
  Board* chat_board = context;
  (void)model;
  heap_caps_free(history);
  anet_chat_boot_release(&chat_board->staging);
  memset(state, 0, sizeof(*state));
}

static const esp_partition_t* FindPartition(uint8_t subtype, const char* label) {
  const esp_partition_t* partition =
      esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)subtype, label);
  if (partition == NULL) {
    ESP_ERROR_CHECK(ESP_ERR_NOT_FOUND);
  }
  return partition;
}

static void ServeLink(void* unused) {
  (void)unused;
  static uint8_t received[READ_CHUNK_BYTES];
  for (;;) {
#if ANET_CHAT_DISPLAY
    // A change waiting to be drawn bounds the wait for the host, so the screen catches up between
    // replies too (specs/0121, SCR-3).
    const int count =
        usb_serial_jtag_read_bytes(received, sizeof(received), anet_chat_screen_wait_ticks());
    anet_chat_screen_draw_if_due();
#else
    const int count = usb_serial_jtag_read_bytes(received, sizeof(received), portMAX_DELAY);
#endif
    size_t offset = 0;
    while (count > 0 && offset < (size_t)count) {
      size_t consumed = 0;
      anet_chat_link_feed(service, received + offset, (size_t)count - offset, &consumed);
      offset += consumed;
    }
  }
}

void app_main(void) {
  usb_serial_jtag_driver_config_t driver = {.tx_buffer_size = 4096, .rx_buffer_size = 8192};
  ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&driver));
  usb_serial_jtag_vfs_use_driver();

  // Each generation step is bounded in milliseconds, set at build time (ES3C-7).
  const esp_task_wdt_config_t watchdog = {
      .timeout_ms = ANET_CHAT_STEP_BOUND_MS, .idle_core_mask = 0, .trigger_panic = true};
  ESP_ERROR_CHECK(esp_task_wdt_reconfigure(&watchdog));

  board.model = FindPartition(MODEL_SUBTYPE, "chat_model");
  board.state = FindPartition(STATE_SUBTYPE, "model_state");
  if (board.state->size < 2 * ANET_MICRO_STATE_COPY_BYTES ||
      anet_device_key_size != ANET_MICRO_DEVICE_KEY_BYTES) {
    ESP_ERROR_CHECK(ESP_ERR_INVALID_SIZE);
  }

  // Generation runs on both cores: matrix rows, lookup tables and attention heads are split with
  // a worker pinned to core 1, which gives the same bits as one core.
  anet_chat_dual_init();
  anet_chat_matvec_hook = anet_chat_matvec_dual;
  anet_chat_lut_hook = anet_chat_lut_dual;
  anet_chat_attn_hook = anet_chat_attn_dual;

  const esp_reset_reason_t reset = esp_reset_reason();
  platform.context = &board;
  platform.model_capacity = board.model->size;
  platform.model_begin_write = BeginWrite;
  platform.model_write = Write;
  platform.model_view = View;
  platform.model_drop_view = DropView;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = NowMicroseconds;
  platform.watch_begin = WatchBegin;
  platform.watch_step = WatchStep;
  platform.watch_end = WatchEnd;
  platform.send = Send;
  platform.stop_requested = StopRequested;
  platform.stage = Stage;
  platform.unstage = Unstage;
#if ANET_CHAT_DISPLAY
  anet_chat_screen_start();
  platform.observe = anet_chat_screen_observe;
  platform.screen_state = anet_chat_screen_state;
#endif
  platform.max_reply_tokens = ANET_DIALOGUE_MAX_NEW;
  memcpy(platform.device_key, anet_device_key, ANET_MICRO_DEVICE_KEY_BYTES);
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
    ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
  }
  service = anet_chat_link_start(storage, &platform);
  if (service == NULL) {
    ESP_ERROR_CHECK(ESP_FAIL);
  }
  xTaskCreateStaticPinnedToCore(ServeLink, "anet_chat_link", SERVICE_TASK_STACK_BYTES, NULL,
                                ANET_CHAT_SERVICE_PRIORITY, service_stack, &service_task, 0);
}
