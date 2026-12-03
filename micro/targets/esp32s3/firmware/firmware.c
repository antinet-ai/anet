/* The ESP32-S3 firmware (specs/0112, ES3-5 to ES3-9 and ES3-12): the link's service over the USB
 * serial and JTAG unit, with its model slots in the flash partitions of partitions.csv, its arenas
 * in internal RAM and PSRAM, the device key built in, and the task watchdog bounding each model
 * run. The image links no radio. Bytes outside frames, such as ESP-IDF's or the runtime's log
 * lines, reach the host on the same port and are skipped by its parser. */
#include <stdint.h>
#include <string.h>

#include "anet_esp_require.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "link/frames.h"
#include "link/service.h"

#define SLOT_SUBTYPE 0x41
#define STATE_SUBTYPE 0x40
#define FLASH_SECTOR_BYTES 4096
#define MMAP_PAGE_BYTES (64 * 1024)
#define SERVICE_TASK_STACK_BYTES (16 * 1024)
#define READ_CHUNK_BYTES 512

extern const uint8_t anet_device_key[];
extern const size_t anet_device_key_size;

typedef struct {
  const esp_partition_t* slots[ANET_MICRO_SLOT_COUNT];
  const esp_partition_t* state;
  const void* views[ANET_MICRO_SLOT_COUNT];
  size_t view_sizes[ANET_MICRO_SLOT_COUNT];
  esp_partition_mmap_handle_t view_handles[ANET_MICRO_SLOT_COUNT];
} Board;

static Board board;
static anet_micro_device_platform platform;
static anet_micro_device_service* service;
static uint8_t* answer;
static StaticTask_t service_task;
static StackType_t service_stack[SERVICE_TASK_STACK_BYTES / sizeof(StackType_t)];

static size_t RoundUp(size_t size, size_t unit) { return (size + unit - 1) / unit * unit; }

static void DropView(int slot) {
  if (board.views[slot] != NULL) {
    esp_partition_munmap(board.view_handles[slot]);
    board.views[slot] = NULL;
    board.view_sizes[slot] = 0;
  }
}

static int SlotErase(void* context, int slot, size_t size) {
  (void)context;
  if (size > board.slots[slot]->size) {
    return 1;
  }
  DropView(slot);
  return esp_partition_erase_range(board.slots[slot], 0, RoundUp(size, FLASH_SECTOR_BYTES)) == ESP_OK
             ? 0
             : 1;
}

static int SlotWrite(void* context, int slot, size_t offset, const uint8_t* data, size_t size) {
  (void)context;
  DropView(slot);
  return esp_partition_write(board.slots[slot], offset, data, size) == ESP_OK ? 0 : 1;
}

static const uint8_t* SlotView(void* context, int slot, size_t size) {
  (void)context;
  const size_t mapped = RoundUp(size, MMAP_PAGE_BYTES);
  if (mapped > board.slots[slot]->size) {
    return NULL;
  }
  if (board.views[slot] != NULL && board.view_sizes[slot] >= mapped) {
    return (const uint8_t*)board.views[slot];
  }
  DropView(slot);
  if (esp_partition_mmap(board.slots[slot], 0, mapped, ESP_PARTITION_MMAP_DATA, &board.views[slot],
                         &board.view_handles[slot]) != ESP_OK) {
    board.views[slot] = NULL;
    return NULL;
  }
  board.view_sizes[slot] = mapped;
  return (const uint8_t*)board.views[slot];
}

static int StateRead(void* context, int copy, uint8_t* bytes) {
  (void)context;
  return esp_partition_read(board.state, (size_t)copy * ANET_MICRO_STATE_COPY_BYTES, bytes,
                            ANET_MICRO_STATE_COPY_BYTES) == ESP_OK
             ? 0
             : 1;
}

static int StateWrite(void* context, int copy, const uint8_t* bytes) {
  (void)context;
  const size_t offset = (size_t)copy * ANET_MICRO_STATE_COPY_BYTES;
  if (esp_partition_erase_range(board.state, offset, ANET_MICRO_STATE_COPY_BYTES) != ESP_OK) {
    return 1;
  }
  return esp_partition_write(board.state, offset, bytes, ANET_MICRO_STATE_COPY_BYTES) == ESP_OK
             ? 0
             : 1;
}

static uint64_t NowMicroseconds(void* context) {
  (void)context;
  return (uint64_t)esp_timer_get_time();
}

// The service task is watched only while a model runs, so an erase of a 6 MB slot, which takes
// tens of seconds, is not mistaken for a model that never ends.
static void WatchBegin(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_add(NULL));
}

static void WatchEnd(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_delete(NULL));
}

static const esp_partition_t* FindPartition(uint8_t subtype, const char* label) {
  const esp_partition_t* partition =
      esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)subtype, label);
  if (partition == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NOT_FOUND);
  }
  return partition;
}

static uint8_t* AllocateArena(size_t size, uint32_t capabilities) {
  uint8_t* arena = heap_caps_aligned_alloc(16, size, capabilities);
  if (arena == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
  return arena;
}

static void ServeLink(void* unused) {
  (void)unused;
  static uint8_t received[READ_CHUNK_BYTES];
  for (;;) {
    const int count = usb_serial_jtag_read_bytes(received, sizeof(received), portMAX_DELAY);
    size_t offset = 0;
    while (count > 0 && offset < (size_t)count) {
      size_t consumed = 0;
      size_t answer_size = 0;
      anet_micro_device_service_feed(service, received + offset, (size_t)count - offset,
                                     &consumed, answer, ANET_MICRO_LINK_MAX_FRAME, &answer_size);
      offset += consumed;
      if (answer_size > 0) {
        usb_serial_jtag_write_bytes(answer, answer_size, portMAX_DELAY);
      }
    }
  }
}

void app_main(void) {
  usb_serial_jtag_driver_config_t driver = {.tx_buffer_size = 4096, .rx_buffer_size = 8192};
  ANET_ESP_REQUIRE(usb_serial_jtag_driver_install(&driver));
  usb_serial_jtag_vfs_use_driver();

  board.slots[0] = FindPartition(SLOT_SUBTYPE, "model_a");
  board.slots[1] = FindPartition(SLOT_SUBTYPE, "model_b");
  board.state = FindPartition(STATE_SUBTYPE, "model_state");
  if (board.state->size < 2 * ANET_MICRO_STATE_COPY_BYTES ||
      anet_device_key_size != ANET_MICRO_DEVICE_KEY_BYTES) {
    ANET_ESP_REQUIRE(ESP_ERR_INVALID_SIZE);
  }

  const esp_reset_reason_t reset = esp_reset_reason();
  platform.context = &board;
  platform.slot_capacity = board.slots[0]->size < board.slots[1]->size ? board.slots[0]->size
                                                                       : board.slots[1]->size;
  platform.slot_erase = SlotErase;
  platform.slot_write = SlotWrite;
  platform.slot_view = SlotView;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = NowMicroseconds;
  platform.watch_begin = WatchBegin;
  platform.watch_end = WatchEnd;
  platform.internal_arena_size = ANET_MICRO_ESP32S3_INTERNAL_ARENA_BYTES;
  platform.internal_arena =
      AllocateArena(platform.internal_arena_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  platform.external_arena_size = ANET_MICRO_ESP32S3_EXTERNAL_ARENA_BYTES;
  platform.external_arena = AllocateArena(platform.external_arena_size, MALLOC_CAP_SPIRAM);
  memcpy(platform.device_key, anet_device_key, ANET_MICRO_DEVICE_KEY_BYTES);
  platform.target_name = "esp32s3";
  platform.kernels_name = ANET_MICRO_ESP32S3_KERNELS_NAME;
  platform.firmware_name = "anet-micro esp32s3 firmware (specs/0112)";
  platform.reset_reason = (uint32_t)reset;
  platform.reset_was_watchdog =
      (reset == ESP_RST_TASK_WDT || reset == ESP_RST_INT_WDT || reset == ESP_RST_WDT) ? 1 : 0;

  // The service's frame and answer buffers are large and not speed-critical, so they live in PSRAM.
  void* storage = AllocateArena(anet_micro_device_service_size(), MALLOC_CAP_SPIRAM);
  answer = AllocateArena(ANET_MICRO_LINK_MAX_FRAME, MALLOC_CAP_SPIRAM);
  service = anet_micro_device_service_start(storage, &platform);
  if (service == NULL) {
    ANET_ESP_REQUIRE(ESP_FAIL);
  }
  xTaskCreateStaticPinnedToCore(ServeLink, "anet_link", SERVICE_TASK_STACK_BYTES, NULL,
                                ANET_MICRO_ESP32S3_SERVICE_PRIORITY, service_stack, &service_task,
                                1);
}
