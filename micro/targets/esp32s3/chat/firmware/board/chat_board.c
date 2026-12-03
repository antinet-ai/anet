#include "chat_board.h"

#include <string.h>

#include "anet_esp_require.h"
#include "esp_err.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "link/service.h"

#define MODEL_SUBTYPE 0x42
#define STATE_SUBTYPE 0x40
#define ERASE_BLOCK_BYTES (64 * 1024)
#define MMAP_PAGE_BYTES (64 * 1024)
#define READ_CHUNK_BYTES 512
#define SEND_CHUNK_BYTES 256
/* A host that reads nothing for this long is gone, and the reply stops. */
#define SEND_PATIENCE_US 10000000

extern const uint8_t anet_device_key[];
extern const size_t anet_device_key_size;

static size_t RoundUp(size_t size, size_t unit) { return (size + unit - 1) / unit * unit; }

static void DropView(void* context) {
  anet_chat_board* board = context;
  if (board->view != NULL) {
    esp_partition_munmap(board->view_handle);
    board->view = NULL;
    board->view_size = 0;
  }
}

static int BeginWrite(void* context) {
  anet_chat_board* board = context;
  DropView(context);
  board->erased_bytes = 0;
  return 0;
}

// The partition is erased a block ahead of the bytes written, so each upload request stays short
// instead of one request erasing the whole partition.
static int Write(void* context, size_t offset, const uint8_t* data, size_t size) {
  anet_chat_board* board = context;
  const size_t end = offset + size;
  if (offset > board->model->size || size > board->model->size - offset) {
    return 1;
  }
  if (end > board->erased_bytes) {
    size_t erase_end = RoundUp(end, ERASE_BLOCK_BYTES);
    if (erase_end > board->model->size) {
      erase_end = board->model->size;
    }
    if (esp_partition_erase_range(board->model, board->erased_bytes,
                                  erase_end - board->erased_bytes) != ESP_OK) {
      return 1;
    }
    board->erased_bytes = erase_end;
  }
  return esp_partition_write(board->model, offset, data, size) == ESP_OK ? 0 : 1;
}

static const uint8_t* View(void* context, size_t size) {
  anet_chat_board* board = context;
  const size_t mapped = RoundUp(size, MMAP_PAGE_BYTES);
  if (mapped > board->model->size) {
    return NULL;
  }
  if (board->view != NULL && board->view_size >= mapped) {
    return board->view;
  }
  DropView(context);
  if (esp_partition_mmap(board->model, 0, mapped, ESP_PARTITION_MMAP_DATA, &board->view,
                         &board->view_handle) != ESP_OK) {
    board->view = NULL;
    return NULL;
  }
  board->view_size = mapped;
  return board->view;
}

static int StateRead(void* context, int copy, uint8_t* bytes) {
  anet_chat_board* board = context;
  return esp_partition_read(board->state, (size_t)copy * ANET_MICRO_STATE_COPY_BYTES, bytes,
                            ANET_MICRO_STATE_COPY_BYTES) == ESP_OK
             ? 0
             : 1;
}

static int StateWrite(void* context, int copy, const uint8_t* bytes) {
  anet_chat_board* board = context;
  const size_t offset = (size_t)copy * ANET_MICRO_STATE_COPY_BYTES;
  if (esp_partition_erase_range(board->state, offset, ANET_MICRO_STATE_COPY_BYTES) != ESP_OK) {
    return 1;
  }
  return esp_partition_write(board->state, offset, bytes, ANET_MICRO_STATE_COPY_BYTES) == ESP_OK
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
  ANET_ESP_REQUIRE(esp_task_wdt_add(NULL));
}

static void WatchStep(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_reset());
}

static void WatchEnd(void* context) {
  (void)context;
  ANET_ESP_REQUIRE(esp_task_wdt_delete(NULL));
}

// Sends without dropping bytes while the host reads: a full buffer stalls generation, and only a
// host that is gone or has read nothing for SEND_PATIENCE_US is given up on.
static int Send(void* context, const uint8_t* frame, size_t size) {
  anet_chat_board* board = context;
  while (size > 0) {
    const size_t chunk = size < SEND_CHUNK_BYTES ? size : SEND_CHUNK_BYTES;
    int sent = board->transport.write(frame, chunk, 0);
    if (sent == 0 && !board->send_gave_up) {
      const int64_t started = esp_timer_get_time();
      while (sent == 0 && board->transport.connected() &&
             esp_timer_get_time() - started < SEND_PATIENCE_US) {
        sent = board->transport.write(frame, chunk, pdMS_TO_TICKS(20));
      }
    }
    if (sent == 0) {
      board->send_gave_up = 1;
      return 1;
    }
    board->send_gave_up = 0;
    frame += sent;
    size -= (size_t)sent;
  }
  return 0;
}

static int StopRequested(void* context) {
  anet_chat_board* board = context;
  uint8_t received[64];
  int stop = 0;
  while (board->transport.read(received, sizeof(received), 0) > 0) {
    stop = 1;
  }
  return stop;
}

static const esp_partition_t* FindPartition(uint8_t subtype, const char* label) {
  const esp_partition_t* partition =
      esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)subtype, label);
  if (partition == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NOT_FOUND);
  }
  return partition;
}

void anet_chat_board_open(anet_chat_board* board) {
  board->model = FindPartition(MODEL_SUBTYPE, "chat_model");
  board->state = FindPartition(STATE_SUBTYPE, "model_state");
  if (board->state->size < 2 * ANET_MICRO_STATE_COPY_BYTES ||
      anet_device_key_size != ANET_MICRO_DEVICE_KEY_BYTES) {
    ANET_ESP_REQUIRE(ESP_ERR_INVALID_SIZE);
  }
}

void anet_chat_board_platform(anet_chat_board* board, anet_chat_link_platform* platform) {
  platform->context = board;
  platform->model_capacity = board->model->size;
  platform->model_begin_write = BeginWrite;
  platform->model_write = Write;
  platform->model_view = View;
  platform->model_drop_view = DropView;
  platform->state_read = StateRead;
  platform->state_write = StateWrite;
  platform->now_microseconds = NowMicroseconds;
  platform->watch_begin = WatchBegin;
  platform->watch_step = WatchStep;
  platform->watch_end = WatchEnd;
  platform->send = Send;
  platform->stop_requested = StopRequested;
  memcpy(platform->device_key, anet_device_key, ANET_MICRO_DEVICE_KEY_BYTES);
}

void anet_chat_board_serve(anet_chat_board* board, anet_chat_link* service, TickType_t (*wait_ticks)(void),
                           void (*after_read)(int received)) {
  static uint8_t received[READ_CHUNK_BYTES];
  for (;;) {
    const TickType_t wait = wait_ticks != NULL ? wait_ticks() : portMAX_DELAY;
    const int count = board->transport.read(received, sizeof(received), wait);
    if (after_read != NULL) {
      after_read(count);
    }
    size_t offset = 0;
    while (count > 0 && offset < (size_t)count) {
      size_t consumed = 0;
      anet_chat_link_feed(service, received + offset, (size_t)count - offset, &consumed);
      offset += consumed;
    }
  }
}
