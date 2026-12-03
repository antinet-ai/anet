/* The synthesizer is one translation unit: its sources define every variable and function at
 * file scope with short names, so they are included here, each made static, and only
 * anet_speech_say is seen outside (specs/0125, SPK-1). */
#include "anet_speech.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "speech_state.h"

/* The imported code indexes its constant tables with values it does not bound (the end marker
 * 255 into an 81-entry table, an index one before the start), so what it read depended on the
 * memory beside each table and its output on the build. Every read is bounded here, and a read
 * past a table gives 0, the value of an entry with no flags or no level; the 2-D timing table is
 * read with indexes below its size. */
#define TABLE_ENTRY(table, index) \
  ((size_t)(index) < sizeof(table) / sizeof((table)[0]) ? (table)[(size_t)(index)] : 0)
#define TABLE_BYTE(table, index) ((unsigned char)TABLE_ENTRY(table, index))
#define read_table_byte(address) (*(const unsigned char*)(address))

static SpeechState speech_state_storage;
static SpeechState* const samdata = &speech_state_storage;

/* The phoneme pass calls the renderer, which comes after it. */
static void Render(void);
static void SetMouthThroat(unsigned char mouth_value, unsigned char throat_value);

#include "speech_letters.inc"
#include "speech_phonemes.inc"
#include "speech_render.inc"

/* The imported passes leave their working variables as they end, and the next utterance reads
 * some before writing them, so the same text sounded different after another. Every variable
 * they change is set back to its starting value before each utterance (SPK-2); the voice's
 * settings and the formant tables are never changed and need no reset. */
static void ResetState(void) {
  memset(&speech_state_storage, 0, sizeof(speech_state_storage));
  A = 0;
  X = 0;
  Y = 0;
  phoneme_a = 0;
  phoneme_x = 0;
  phoneme_y = 0;
  mem39 = 0;
  mem44 = 0;
  mem47 = 0;
  mem49 = 0;
  mem50 = 0;
  mem51 = 0;
  mem53 = 0;
  mem56 = 0;
  mem59 = 0;
  bufferpos = 0;
  oldtimetableindex = 0;
  memset(lastAry, 0, sizeof(lastAry));
}

/* The marker that ends the text for the letter-to-sound rules. */
#define TEXT_END '['

typedef struct {
  anet_speech_sample sample;
  void* context;
} SampleSink;

/* Where the renderer's samples go during one utterance; static because the renderer keeps the
 * pointer it is given. */
static SampleSink sink;

static void PassSample(void* context, unsigned char sample) {
  const SampleSink* target = context;
  target->sample(target->context, sample);
}

static char SpokenCharacter(unsigned char byte) {
  if (isalnum(byte)) {
    return (char)toupper(byte);
  }
  if (byte == '.' || byte == ',' || byte == '?' || byte == '!' || byte == '\'' || byte == '-') {
    return (char)byte;
  }
  return ' ';
}

anet_speech_result anet_speech_say(const char* text, size_t size, anet_speech_sample sample,
                                   void* context) {
  if (sample == NULL || size > ANET_SPEECH_MAX_TEXT || (text == NULL && size > 0)) {
    return ANET_SPEECH_BAD_REQUEST;
  }
  char spoken[256];
  size_t length = 0;
  bool has_word = false;
  for (size_t index = 0; index < size; ++index) {
    spoken[length] = SpokenCharacter((unsigned char)text[index]);
    has_word = has_word || spoken[length] != ' ';
    ++length;
  }
  if (!has_word) {
    return ANET_SPEECH_SPOKEN;
  }
  ResetState();
  spoken[length] = TEXT_END;
  spoken[length + 1] = '\0';
  if (!TextToPhonemes(spoken)) {
    return ANET_SPEECH_UNSPEAKABLE;
  }
  // The rules write phonemes with an 8-bit index and end them with a marker, not a NUL, so a text
  // whose phonemes pass 255 bytes wraps inside the buffer and leaves no end; reading it stops at
  // the buffer's end (found by the fuzz target, SPK-3).
  spoken[sizeof(spoken) - 1] = '\0';
  SetInput(spoken);
  sink.sample = sample;
  sink.context = context;
  return SpeechMain(PassSample, &sink) ? ANET_SPEECH_SPOKEN : ANET_SPEECH_UNSPEAKABLE;
}
