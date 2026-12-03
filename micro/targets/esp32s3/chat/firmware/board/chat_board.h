/* What the Espressif chat firmwares share (specs/0113, 0122): the chat model's flash partition
 * written and mapped, the state record, the clock, the task watchdog around each reply, the link's
 * bytes over the chip's transport, and the loop that feeds the service. Each chip's firmware adds
 * its transport, how it stages a model, and its names. */
#ifndef ANET_CHAT_BOARD_H_
#define ANET_CHAT_BOARD_H_

#include <stddef.h>
#include <stdint.h>

#include "chat_link.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"

/* The port the link runs over: the ESP32-S3's own USB unit, or a UART behind a USB bridge. */
typedef struct {
  /* Bytes read into bytes[0..capacity), waiting up to wait ticks for the first; 0 when none. */
  int (*read)(uint8_t* bytes, size_t capacity, TickType_t wait);
  /* Bytes of bytes[0..size) taken for sending, waiting up to wait ticks for room; 0 when none. */
  int (*write)(const uint8_t* bytes, size_t size, TickType_t wait);
  /* Whether a host is there to read; a host that is gone is not waited for. */
  int (*connected)(void);
} anet_chat_board_transport;

typedef struct {
  anet_chat_board_transport transport;
  const esp_partition_t* model;
  const esp_partition_t* state;
  const void* view;
  size_t view_size;
  esp_partition_mmap_handle_t view_handle;
  size_t erased_bytes;
  int send_gave_up;
  /* The chip firmware's own state, for its stage and unstage hooks. */
  void* chip;
} anet_chat_board;

/* Finds the chat_model and model_state partitions and checks the built-in device key; stops the
 * board with ESP-IDF's error check when either is missing or the wrong size. */
void anet_chat_board_open(anet_chat_board* board);

/* Fills platform with the board as its context and the shared hooks: the model partition, the
 * state record, the clock, the watchdog, sending and stop requests, and the device key. The chip
 * firmware sets the rest (stage, unstage, names, reset reason, the screen's hooks). */
void anet_chat_board_platform(anet_chat_board* board, anet_chat_link_platform* platform);

/* Feeds the service whatever the transport reads, forever. wait_ticks bounds each read and
 * after_read runs after it with the number of bytes read, before they are fed (the screen's
 * redraw, specs/0121; stories written alone, specs/0124); both may be NULL. */
void anet_chat_board_serve(anet_chat_board* board, anet_chat_link* service, TickType_t (*wait_ticks)(void),
                           void (*after_read)(int received));

#endif  // ANET_CHAT_BOARD_H_
