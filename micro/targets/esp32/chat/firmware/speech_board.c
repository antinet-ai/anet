#include "speech_board.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "anet_esp_require.h"
#include "anet_speech.h"
#include "driver/dac_continuous.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"

/* Holds a story's longest opening (ANET_CHAT_LINK_MAX_TEXT) with the unspoken rest of the last
 * story, which SPK-5 keeps under BEHIND_BYTES plus one piece of text. */
#define TEXT_BUFFER_BYTES 1280
#define BEHIND_BYTES 160
/* Marks the start of a new story in the buffer; story text never carries it (it is read as a
 * space before it is queued). */
#define STORY_MARKER 0
/* A sentence that has not ended is spoken after this long with no new text. */
#define QUIET_MS 600
#define SAMPLE_BLOCK 256
#define SPEECH_TASK_STACK_BYTES (6 * 1024)
#define SPEECH_TASK_CORE 1
#define SPEECH_TASK_PRIORITY 1

static StaticStreamBuffer_t text_buffer_state;
static uint8_t text_buffer_storage[TEXT_BUFFER_BYTES + 1];
static StreamBufferHandle_t text_buffer;

static StaticTask_t speech_task;
static StackType_t speech_stack[SPEECH_TASK_STACK_BYTES / sizeof(StackType_t)];

static dac_continuous_handle_t dac;
static uint8_t sample_block[SAMPLE_BLOCK];
static size_t sample_count;

static char sentence[ANET_SPEECH_MAX_TEXT];
static size_t sentence_size;

/* Stories begun by the service and story markers the speech task has reached: while they differ,
 * what the task holds belongs to a story that has been replaced, and it is dropped. */
static atomic_uint stories_begun;
static atomic_uint stories_reached;
/* The speech task holds text it has taken from the buffer and not yet spoken. */
static atomic_bool holding;

static bool Replaced(void) {
  return atomic_load(&stories_reached) != atomic_load(&stories_begun);
}

static void WriteSamples(void) {
  if (sample_count > 0) {
    ANET_ESP_REQUIRE(dac_continuous_write(dac, sample_block, sample_count, NULL, -1));
    sample_count = 0;
  }
}

/* A replaced story's sentence is still synthesized to its end, but none of it is played. */
static void PlaySample(void* context, uint8_t sample) {
  (void)context;
  if (Replaced()) {
    sample_count = 0;
    return;
  }
  sample_block[sample_count] = sample;
  ++sample_count;
  if (sample_count == SAMPLE_BLOCK) {
    WriteSamples();
  }
}

static void SpeakSentence(void) {
  if (sentence_size == 0) {
    return;
  }
  const anet_speech_result result = anet_speech_say(sentence, sentence_size, PlaySample, NULL);
  if (result == ANET_SPEECH_BAD_REQUEST) {
    esp_system_abort("anet_speech_say refused a sentence the speech task built");
  }
  // A sentence the letter-to-sound rules cannot say is skipped, as a reader skips a word.
  if (!Replaced()) {
    WriteSamples();
  }
  sample_count = 0;
  sentence_size = 0;
}

static bool EndsSentence(char character) {
  return character == '.' || character == '!' || character == '?' || character == '\n';
}

/* A full sentence buffer is spoken up to its last space, and the word it cut carries over. */
static void SpeakFullSentence(void) {
  size_t cut = sentence_size;
  while (cut > 0 && sentence[cut - 1] != ' ') {
    --cut;
  }
  if (cut == 0) {
    SpeakSentence();
    return;
  }
  char carried[ANET_SPEECH_MAX_TEXT];
  const size_t carried_size = sentence_size - cut;
  memcpy(carried, &sentence[cut], carried_size);
  sentence_size = cut;
  SpeakSentence();
  memcpy(sentence, carried, carried_size);
  sentence_size = carried_size;
  atomic_store(&holding, sentence_size > 0);
}

static void Speak(void* unused) {
  (void)unused;
  for (;;) {
    uint8_t byte = 0;
    const TickType_t wait = sentence_size > 0 ? pdMS_TO_TICKS(QUIET_MS) : portMAX_DELAY;
    if (xStreamBufferReceive(text_buffer, &byte, 1, wait) == 0) {
      SpeakSentence();
      atomic_store(&holding, false);
      continue;
    }
    atomic_store(&holding, true);
    if (byte == STORY_MARKER) {
      atomic_fetch_add(&stories_reached, 1);
      sentence_size = 0;
    } else if (!Replaced()) {
      sentence[sentence_size] = (char)byte;
      ++sentence_size;
      if (EndsSentence((char)byte)) {
        SpeakSentence();
      } else if (sentence_size == sizeof(sentence)) {
        SpeakFullSentence();
      }
    }
    atomic_store(&holding, sentence_size > 0);
  }
}

/* Queues text without waiting; the writer's pause (SPK-5) keeps room for it, so text that does not
 * fit is a fault in that bound, and stops the board. */
static void Queue(const uint8_t* text, size_t size) {
  uint8_t mapped[64];
  size_t done = 0;
  while (done < size) {
    size_t chunk = size - done < sizeof(mapped) ? size - done : sizeof(mapped);
    for (size_t index = 0; index < chunk; ++index) {
      const uint8_t byte = text[done + index];
      mapped[index] = byte == STORY_MARKER ? ' ' : byte;
    }
    if (xStreamBufferSend(text_buffer, mapped, chunk, 0) != chunk) {
      esp_system_abort("the speech buffer had no room for story text");
    }
    done += chunk;
  }
}

void anet_speech_board_start(void) {
  text_buffer = xStreamBufferCreateStatic(sizeof(text_buffer_storage) - 1, 1, text_buffer_storage,
                                          &text_buffer_state);
  if (text_buffer == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
  const dac_continuous_config_t config = {
      .chan_mask = DAC_CHANNEL_MASK_CH1,
      .desc_num = 4,
      .buf_size = 512,
      .freq_hz = ANET_SPEECH_SAMPLE_RATE,
      .offset = 0,
      .clk_src = DAC_DIGI_CLK_SRC_DEFAULT,
      .chan_mode = DAC_CHANNEL_MODE_SIMUL,
  };
  ANET_ESP_REQUIRE(dac_continuous_new_channels(&config, &dac));
  ANET_ESP_REQUIRE(dac_continuous_enable(dac));
  if (xTaskCreateStaticPinnedToCore(Speak, "anet_speech", SPEECH_TASK_STACK_BYTES, NULL,
                                    SPEECH_TASK_PRIORITY, speech_stack, &speech_task,
                                    SPEECH_TASK_CORE) == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
}

void anet_speech_board_observe(const anet_chat_link_event* event) {
  switch (event->kind) {
    case ANET_CHAT_LINK_EVENT_READING: {
      atomic_fetch_add(&stories_begun, 1);
      const uint8_t marker = STORY_MARKER;
      if (xStreamBufferSend(text_buffer, &marker, 1, 0) != 1) {
        esp_system_abort("the speech buffer had no room for a new story");
      }
      if (event->text_size > 0) {
        Queue(event->text, event->text_size);
      }
      break;
    }
    case ANET_CHAT_LINK_EVENT_TEXT:
      Queue(event->text, event->text_size);
      break;
    case ANET_CHAT_LINK_EVENT_MODEL:
    case ANET_CHAT_LINK_EVENT_REPLY_END:
    case ANET_CHAT_LINK_EVENT_RESET:
      break;
  }
}

bool anet_speech_board_behind(void) {
  return xStreamBufferBytesAvailable(text_buffer) > BEHIND_BYTES;
}

bool anet_speech_board_busy(void) {
  return atomic_load(&holding) || xStreamBufferBytesAvailable(text_buffer) > 0;
}
