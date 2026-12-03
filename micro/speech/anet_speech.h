/* English text to speech on a microcontroller (specs/0125): a formant synthesizer with letter-to-
 * sound rules, 8-bit unsigned samples at ANET_SPEECH_SAMPLE_RATE, one utterance at a time. It
 * keeps one static working state, so one task speaks at a time. */
#ifndef ANET_SPEECH_H_
#define ANET_SPEECH_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_SPEECH_SAMPLE_RATE 22050
/* The longest text one call speaks. The letter-to-sound pass writes its phonemes into a 256-byte
 * buffer, about one and a half phoneme bytes for each letter of English, so a longer text would
 * be cut short and garbled (though never read or written outside the buffer). */
#define ANET_SPEECH_MAX_TEXT 120

typedef enum anet_speech_result {
  ANET_SPEECH_SPOKEN = 0,
  /* Longer than ANET_SPEECH_MAX_TEXT, or no sample callback. */
  ANET_SPEECH_BAD_REQUEST = 1,
  /* The letter-to-sound rules or the phoneme parser found no way to say the text. */
  ANET_SPEECH_UNSPEAKABLE = 2,
} anet_speech_result;

/* Receives each sample in order; it may block, which only paces the synthesis. */
typedef void (*anet_speech_sample)(void* context, uint8_t sample);

/* Speaks `size` bytes of `text`: letters, digits, spaces and . , ? ! ' - are spoken, any other
 * byte is read as a space. An empty or all-space text gives no samples. */
anet_speech_result anet_speech_say(const char* text, size_t size, anet_speech_sample sample,
                                   void* context);

#ifdef __cplusplus
}
#endif

#endif  // ANET_SPEECH_H_
