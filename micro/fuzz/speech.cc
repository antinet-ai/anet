// libFuzzer entry point for the speech synthesizer (specs/0125, SPK-3): the input is spoken as
// text, its first ANET_SPEECH_MAX_TEXT bytes when it is longer. Every byte value reaches the
// letter-to-sound rules as a letter, digit, mark or space.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "anet_speech.h"

namespace {

void Count(void* context, uint8_t sample) {
  (void)sample;
  ++*static_cast<size_t*>(context);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const size_t spoken = size > ANET_SPEECH_MAX_TEXT ? ANET_SPEECH_MAX_TEXT : size;
  size_t samples = 0;
  const anet_speech_result result =
      anet_speech_say(reinterpret_cast<const char*>(data), spoken, Count, &samples);
  if (result == ANET_SPEECH_BAD_REQUEST) {
    std::fprintf(stderr, "speech fuzz: a text of %zu bytes was refused\n", spoken);
    std::abort();
  }
  return 0;
}
