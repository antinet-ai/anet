// The device side of the serial link (specs/0112, ES3-6 to ES3-9 and ES3-12): two signed model
// slots, a state record that names the active one, and the requests of frames.h. Everything the
// board provides comes through anet_micro_device_platform, so the same code runs in the firmware,
// in host tests and under the fuzzer.
//
// Payloads (little-endian):
//   PUT_BEGIN  kind (u8: 0 runtime model, 1 tree file), 3 zero bytes, size (u32), signature (64)
//              -> slot being written (u8)
//   PUT_CHUNK  offset (u32), bytes                   -> bytes written so far (u32)
//   PUT_END    nothing                               -> load record
//   ROLLBACK   nothing                               -> load record
//   INFER      the inputs' bytes, in order           -> answer record
//   INFO       nothing                               -> info record
//   ERROR      code (u16), next sequence the device accepts (u32), message length (u8), message
// Precision and output types are anet_micro_type codes, with ANET_MICRO_LINK_TYPE_FLOAT64 for a
// 64-bit tree model.
// Load and answer records start with the target and kernels names (u8 length + bytes each), so
// each record names the hardware and kernel library that produced it (ES3-9).
// Load record: slot (u8), kind (u8), precision (u8), arena (u8: 0 internal, 1 external, 2 none),
//   model SHA-256 (32), arena bytes used (u32), verify and load time in microseconds (u32),
//   model size (u32).
// Answer record: model SHA-256 (32), slot (u8), precision (u8), time in microseconds (u32),
//   output count (u32), then per output: type (u8, anet_micro_type), size (u32), bytes. A tree
//   answers twice: its outputs, then its sums before the post-processor.
// Info record: version (u16) = 5, target, kernels and firmware names (u8 length + bytes each),
//   reset reason (u32, the platform's code), watchdog reset (u8), active slot (u8, 0xFF none),
//   serving (u8), per slot: state (u8: 0 empty, 1 verified, 2 refused, 3 not checked since the
//   board started), kind (u8), size (u32),
//   SHA-256 (32); internal and external arena bytes (u32 each), largest chunk (u32), device
//   key (32); since version 5 (specs/0133 BDG-7), largest request payload (u32), arena bytes in
//   all (u32), the operator list's name (u8 length + bytes) and its file's SHA-256 (32).
#ifndef ANET_MICRO_LINK_SERVICE_H_
#define ANET_MICRO_LINK_SERVICE_H_

#include <stddef.h>
#include <stdint.h>

#include "frames.h"
#include "model_signature.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_MICRO_SLOT_COUNT 2
#define ANET_MICRO_LINK_TYPE_FLOAT64 64
#define ANET_MICRO_STATE_COPY_BYTES 4096

typedef enum anet_micro_model_kind {
  ANET_MICRO_MODEL_RUNTIME = 0,
  ANET_MICRO_MODEL_TREES = 1,
  // A chat model, served only by the chat firmware (specs/0113).
  ANET_MICRO_MODEL_CHAT = 2
} anet_micro_model_kind;

typedef enum anet_micro_link_error {
  ANET_MICRO_LINK_ERROR_FRAME = 1,
  ANET_MICRO_LINK_ERROR_SEQUENCE = 2,
  ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST = 3,
  ANET_MICRO_LINK_ERROR_PAYLOAD = 4,
  ANET_MICRO_LINK_ERROR_NO_UPLOAD = 5,
  ANET_MICRO_LINK_ERROR_STORAGE = 6,
  ANET_MICRO_LINK_ERROR_SIGNATURE = 7,
  ANET_MICRO_LINK_ERROR_MODEL = 8,
  ANET_MICRO_LINK_ERROR_NO_MODEL = 9,
  ANET_MICRO_LINK_ERROR_INFERENCE = 10,
  ANET_MICRO_LINK_ERROR_ANSWER_TOO_LARGE = 11
} anet_micro_link_error;

// What the board provides. Every function returns 0 on success.
typedef struct anet_micro_device_platform {
  void* context;
  size_t slot_capacity;
  // Erases at least the first `size` bytes of a slot.
  int (*slot_erase)(void* context, int slot, size_t size);
  int (*slot_write)(void* context, int slot, size_t offset, const uint8_t* data, size_t size);
  // A read-only view of a slot's first `size` bytes, aligned to 16 bytes, valid until the slot is
  // next erased or written.
  const uint8_t* (*slot_view)(void* context, int slot, size_t size);
  // Two copies of the state record, each ANET_MICRO_STATE_COPY_BYTES.
  int (*state_read)(void* context, int copy, uint8_t* bytes);
  int (*state_write)(void* context, int copy, const uint8_t* bytes);
  uint64_t (*now_microseconds)(void* context);
  // Bounds one model run (ES3-12): the board restarts if watch_end does not follow in time.
  void (*watch_begin)(void* context);
  void (*watch_end)(void* context);
  uint8_t* internal_arena;
  size_t internal_arena_size;
  uint8_t* external_arena;
  size_t external_arena_size;
  uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES];
  const char* target_name;
  const char* kernels_name;
  const char* firmware_name;
  uint32_t reset_reason;
  uint8_t reset_was_watchdog;
} anet_micro_device_platform;

typedef struct anet_micro_device_service anet_micro_device_service;

// The service's state lives in storage the caller gives, at least anet_micro_device_service_size
// bytes aligned to 16. Starting reads the state record and serves the active slot only if its
// signature verifies and it loads; it never switches slots on its own.
size_t anet_micro_device_service_size(void);
anet_micro_device_service* anet_micro_device_service_start(void* storage,
                                                           const anet_micro_device_platform* platform);

// Feeds bytes from the host. Each complete frame, and each refused one, produces one answer frame
// in answer; *answer_size is 0 when the bytes held no complete or refused frame. Bytes outside a
// frame are dropped without an answer. *consumed reports how many bytes of data were used, so
// the caller sends each answer before feeding the rest.
void anet_micro_device_service_feed(anet_micro_device_service* service, const uint8_t* data,
                                    size_t size, size_t* consumed, uint8_t* answer,
                                    size_t answer_capacity, size_t* answer_size);

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_LINK_SERVICE_H_
