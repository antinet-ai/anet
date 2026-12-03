// The chat firmware's side of the serial link (specs/0113, ES3C-4 to ES3C-8): one signed chat
// model, the state record of specs/0112 naming it, and chat over the frames of
// micro/src/link/frames.h. Everything the board provides comes through anet_chat_link_platform,
// so the same code runs in the firmware, in host tests and under the fuzzer.
//
// Requests and their answers (little-endian):
//   INFO        nothing -> info record
//   PUT_BEGIN   kind (u8) = 2, 3 zero bytes, size (u32), signature (64) -> slot (u8) = 0
//   PUT_CHUNK   offset (u32), bytes -> bytes written so far (u32)
//   PUT_END     nothing -> load record
//   CHAT        the user's text, 1 to ANET_CHAT_LINK_MAX_TEXT bytes -> answer parts, each part
//               kind (u8) then its bytes: first kind 2, the prompt's token count and the context
//               used (u32 each, specs/0073 DGW-13); then kind 0 parts, reply text that ends on a
//               whole UTF-8 character; and last kind 1, the reply record
//   CHAT_RESET  nothing -> context used (u32): a new conversation
//   ERROR       as in micro/src/link/service.h
// INFER and ROLLBACK are refused: this firmware runs no decision model and keeps no earlier
// chat model, which comes back by uploading it again (ES3C-8).
// Any byte the host sends while a reply streams stops the reply, and is dropped.
//
// Load record: target and kernels names (u8 length + bytes each), model SHA-256 (32), model
//   size (u32), verify and load time in microseconds (u32), context size and context used by
//   the system turn in tokens (u32 each), model bytes moved to faster memory and model bytes
//   read where they are stored (u32 each).
// Reply record: target and kernels names, model SHA-256 (32), prompt tokens (u32), reply tokens
//   (u32), prompt time and reply time in microseconds (u32 each), reply tokens per second times
//   1000 (u32), context used and context size in tokens (u32 each), earlier turns dropped (u32),
//   why the reply ended (u8: 0 end of turn, 1 reply token limit, 2 full context, 3 stop
//   request), FNV-1a of the conversation's token ids (u32), which equals another build's only
//   when every token matched.
// Info record: version (u16) = 4, target, kernels and firmware names, reset reason (u32, the
//   platform's code), watchdog reset (u8), model state (u8: 0 none, 1 served, 2 refused,
//   3 upload in progress), model size (u32), model SHA-256 (32), context size and context used
//   (u32 each), device key (32), why the model is not served (u8 length + bytes, empty when it
//   is), screen (u8: 0 none built in, 1 working, 2 absent, 3 failed; specs/0121 SCR-5), text mode
//   (u8: 0 no model served, 1 chat, 2 completion; specs/0122 E32-12).
#ifndef ANET_CHAT_LINK_H_
#define ANET_CHAT_LINK_H_

#include <stddef.h>
#include <stdint.h>

#include "anet_chat.h"
#include "link/frames.h"
#include "model_signature.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_CHAT_LINK_MAX_TEXT 1024
#define ANET_CHAT_LINK_INFO_VERSION 4

typedef enum anet_chat_link_model_state {
  ANET_CHAT_LINK_MODEL_NONE = 0,
  ANET_CHAT_LINK_MODEL_SERVED = 1,
  ANET_CHAT_LINK_MODEL_REFUSED = 2,
  ANET_CHAT_LINK_MODEL_UPLOADING = 3
} anet_chat_link_model_state;

typedef enum anet_chat_link_reply_end {
  ANET_CHAT_LINK_END_OF_TURN = 0,
  ANET_CHAT_LINK_END_TOKEN_LIMIT = 1,
  ANET_CHAT_LINK_END_FULL_CONTEXT = 2,
  ANET_CHAT_LINK_END_STOP_REQUEST = 3
} anet_chat_link_reply_end;

// How a served model takes a message (specs/0122, E32-12): a byte-level BPE model chats in turns,
// a scored-piece model continues the message as a new text.
typedef enum anet_chat_link_text_mode {
  ANET_CHAT_LINK_TEXT_NONE = 0,
  ANET_CHAT_LINK_TEXT_CHAT = 1,
  ANET_CHAT_LINK_TEXT_COMPLETION = 2,
} anet_chat_link_text_mode;

typedef enum anet_chat_link_screen_state {
  ANET_CHAT_LINK_SCREEN_NONE = 0,
  ANET_CHAT_LINK_SCREEN_WORKING = 1,
  ANET_CHAT_LINK_SCREEN_ABSENT = 2,
  ANET_CHAT_LINK_SCREEN_FAILED = 3
} anet_chat_link_screen_state;

// What the service tells a board's screen (specs/0121, SCR-2).
typedef enum anet_chat_link_event_kind {
  // The model's state changed: model_state, and reason when it is not served.
  ANET_CHAT_LINK_EVENT_MODEL = 0,
  // A message was accepted and its prompt is being read; in completion mode text holds the message
  // (a story's opening, specs/0123), otherwise none.
  ANET_CHAT_LINK_EVENT_READING = 1,
  // A piece of reply text, the same bytes the host is sent.
  ANET_CHAT_LINK_EVENT_TEXT = 2,
  // The reply ended: tokens_per_second_times_1000, context_used and context_size.
  ANET_CHAT_LINK_EVENT_REPLY_END = 3,
  // A new conversation began: context_used and context_size.
  ANET_CHAT_LINK_EVENT_RESET = 4
} anet_chat_link_event_kind;

typedef struct anet_chat_link_event {
  anet_chat_link_event_kind kind;
  uint8_t model_state;
  const char* reason;
  const uint8_t* text;
  size_t text_size;
  uint32_t tokens_per_second_times_1000;
  uint32_t context_used;
  uint32_t context_size;
} anet_chat_link_event;

// Where staging put the model's bytes: moved to faster memory, or read where they are stored.
typedef struct anet_chat_link_staging {
  size_t moved_bytes;
  size_t stored_bytes;
} anet_chat_link_staging;

// What the board provides. Functions returning int return 0 on success.
typedef struct anet_chat_link_platform {
  void* context;
  // The most model bytes the board can store.
  size_t model_capacity;
  // Starts a new upload: the stored model is no longer read after this call.
  int (*model_begin_write)(void* context);
  // Writes the next bytes of an upload, in order from offset 0, preparing the storage as it goes.
  int (*model_write)(void* context, size_t offset, const uint8_t* data, size_t size);
  // A read-only view of the stored model's first `size` bytes, aligned to 64 bytes, valid until
  // model_drop_view or model_begin_write.
  const uint8_t* (*model_view)(void* context, size_t size);
  void (*model_drop_view)(void* context);
  // Two copies of the state record, each ANET_MICRO_STATE_COPY_BYTES.
  int (*state_read)(void* context, int copy, uint8_t* bytes);
  int (*state_write)(void* context, int copy, const uint8_t* bytes);
  uint64_t (*now_microseconds)(void* context);
  // Bound each generation step (ES3C-7): the board restarts if watch_step or watch_end does not
  // follow watch_begin or the previous watch_step in time.
  void (*watch_begin)(void* context);
  void (*watch_step)(void* context);
  void (*watch_end)(void* context);
  // Sends one encoded frame to the host; nonzero when the host can no longer be reached.
  int (*send)(void* context, const uint8_t* frame, size_t size);
  // Nonzero when the host has sent bytes since the reply began; those bytes are dropped.
  int (*stop_requested)(void* context);
  // Fills every buffer of `state` the model needs, with state->seq_len set, and a history of at
  // least state->seq_len token ids; it may move the model's tensors to faster memory. On failure
  // it writes why into `reason` and releases what it took.
  int (*stage)(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t** history,
               anet_chat_link_staging* staging, char* reason, size_t reason_size);
  // Releases what stage took.
  void (*unstage)(void* context, anet_chat_model* model, anet_chat_state* state, uint16_t* history);
  // Optional, NULL on a board without a screen (specs/0121): told what the service does. The
  // event's pointers are valid only during the call, which must not send to the host or block.
  void (*observe)(void* context, const anet_chat_link_event* event);
  // Optional, NULL when no screen is built in: an anet_chat_link_screen_state.
  uint8_t (*screen_state)(void* context);
  // The reply token limit (ES3C-6's 256-token limit on the board).
  int max_reply_tokens;
  uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES];
  const char* target_name;
  const char* kernels_name;
  const char* firmware_name;
  uint32_t reset_reason;
  uint8_t reset_was_watchdog;
} anet_chat_link_platform;

typedef struct anet_chat_link anet_chat_link;

// The service's state lives in storage the caller gives, at least anet_chat_link_size bytes
// aligned to 16. Starting reads the state record and serves the stored chat model only if its
// signature verifies and it loads (ES3C-4).
size_t anet_chat_link_size(void);
anet_chat_link* anet_chat_link_start(void* storage, const anet_chat_link_platform* platform);

// Feeds bytes from the host until one frame, or one refused frame, has been answered through
// platform->send, or until every byte is used. *consumed reports how many bytes of data were
// used. Bytes outside a frame are dropped without an answer.
void anet_chat_link_feed(anet_chat_link* link, const uint8_t* data, size_t size, size_t* consumed);

// What anet_chat_link_write_alone did (specs/0124).
typedef enum anet_chat_link_alone_result {
  ANET_CHAT_LINK_ALONE_WRITTEN = 0,
  ANET_CHAT_LINK_ALONE_NOT_SERVED = 1,
  // The served model chats in turns; only a model that completes text writes alone.
  ANET_CHAT_LINK_ALONE_NOT_COMPLETION = 2,
  // Empty or longer than ANET_CHAT_LINK_MAX_TEXT, or no interrupted callback.
  ANET_CHAT_LINK_ALONE_BAD_REQUEST = 3,
  // The model failed while writing, or the opening does not fit the context.
  ANET_CHAT_LINK_ALONE_FAILED = 4
} anet_chat_link_alone_result;

typedef struct anet_chat_link_alone_story {
  uint32_t new_tokens;
  uint32_t tokens_per_second_times_1000;
  // FNV-1a of the story's token ids, as a host's reply record carries it.
  uint32_t history_fnv1a;
  // An anet_chat_link_reply_end; a stop request is the host interrupting.
  uint8_t end;
} anet_chat_link_alone_story;

// Writes one story from `text` with no host (specs/0124): the observer hears it as it hears a
// host's reply and nothing is sent. After each step `interrupted` is asked whether the host has
// started talking, which stops the story; it must not take the host's bytes.
anet_chat_link_alone_result anet_chat_link_write_alone(anet_chat_link* link, const char* text,
                                                       size_t size,
                                                       int (*interrupted)(void* context),
                                                       void* interrupted_context,
                                                       anet_chat_link_alone_story* story);

// Releases what the served model holds, for a host that ends the service.
void anet_chat_link_stop(anet_chat_link* link);

#ifdef __cplusplus
}
#endif

#endif  // ANET_CHAT_LINK_H_
