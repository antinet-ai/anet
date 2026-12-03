/* The speech library's checks on the host (specs/0125, SPK-1 and SPK-2):
 *
 *   anet_micro_speech_tests <story openings file> */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "anet_speech.h"

static int failures = 0;

#define SPEECH_CHECK(expression)                                                            \
  do {                                                                                      \
    if (!(expression)) {                                                                    \
      fprintf(stderr, "  %s:%d: check failed: %s\n", __FILE__, __LINE__, #expression);      \
      ++failures;                                                                           \
      return;                                                                               \
    }                                                                                       \
  } while (0)

typedef struct {
  size_t count;
  uint32_t fnv1a;
  uint8_t lowest;
  uint8_t highest;
} Heard;

static void Listen(void* context, uint8_t sample) {
  Heard* heard = context;
  if (heard->count == 0 || sample < heard->lowest) {
    heard->lowest = sample;
  }
  if (heard->count == 0 || sample > heard->highest) {
    heard->highest = sample;
  }
  heard->fnv1a = (heard->fnv1a ^ sample) * 16777619u;
  ++heard->count;
}

static anet_speech_result Say(const char* text, size_t size, Heard* heard) {
  memset(heard, 0, sizeof(*heard));
  heard->fnv1a = 2166136261u;
  return anet_speech_say(text, size, Listen, heard);
}

static anet_speech_result SayText(const char* text, Heard* heard) {
  return Say(text, strlen(text), heard);
}

/* A sentence is heard: between 0.5 and 10 seconds of samples that move, the same on every run,
 * and the samples this build has always given (a change to the synthesizer shows here). */
static void ASentenceIsSpokenTheSameEveryTime(void) {
  Heard first;
  Heard second;
  SPEECH_CHECK(SayText("Once upon a time, there was a little girl named Lily.", &first) ==
               ANET_SPEECH_SPOKEN);
  SPEECH_CHECK(first.count > ANET_SPEECH_SAMPLE_RATE / 2);
  SPEECH_CHECK(first.count < ANET_SPEECH_SAMPLE_RATE * 10);
  SPEECH_CHECK(first.highest - first.lowest > 64);
  SPEECH_CHECK(SayText("Hello world", &second) == ANET_SPEECH_SPOKEN);
  SPEECH_CHECK(SayText("Once upon a time, there was a little girl named Lily.", &second) ==
               ANET_SPEECH_SPOKEN);
  SPEECH_CHECK(second.count == first.count && second.fnv1a == first.fnv1a);
  SPEECH_CHECK(first.count == 88888 && first.fnv1a == 0xe16071e9u);
}

/* Bytes outside the spoken set are read as spaces (SPK-2). */
static void OtherBytesAreSpaces(void) {
  Heard plain;
  Heard marked;
  SPEECH_CHECK(SayText("Once upon a time", &plain) == ANET_SPEECH_SPOKEN);
  SPEECH_CHECK(SayText("once\x01upon\xff" "a\ttime", &marked) == ANET_SPEECH_SPOKEN);
  SPEECH_CHECK(marked.count == plain.count && marked.fnv1a == plain.fnv1a);
}

/* A text too long, no callback or nothing to say (SPK-2). */
static void BadOrEmptyRequests(void) {
  char longest[ANET_SPEECH_MAX_TEXT + 1];
  memset(longest, 'a', sizeof(longest));
  Heard heard;
  SPEECH_CHECK(Say(longest, sizeof(longest), &heard) == ANET_SPEECH_BAD_REQUEST);
  SPEECH_CHECK(heard.count == 0);
  SPEECH_CHECK(anet_speech_say("Hi", 2, NULL, NULL) == ANET_SPEECH_BAD_REQUEST);
  SPEECH_CHECK(Say("", 0, &heard) == ANET_SPEECH_SPOKEN && heard.count == 0);
  SPEECH_CHECK(SayText("  \x02  ", &heard) == ANET_SPEECH_SPOKEN && heard.count == 0);
  SPEECH_CHECK(Say(longest, ANET_SPEECH_MAX_TEXT, &heard) != ANET_SPEECH_BAD_REQUEST);
}

static const char* openings_path;

/* Every story opening the board starts from is spoken. */
static void EveryStoryOpeningIsSpoken(void) {
  FILE* file = fopen(openings_path, "r");
  SPEECH_CHECK(file != NULL);
  char line[256];
  int spoken = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    const size_t size = strcspn(line, "\n");
    if (size == 0) {
      continue;
    }
    Heard heard;
    const anet_speech_result result = Say(line, size, &heard);
    if (result != ANET_SPEECH_SPOKEN || heard.count == 0) {
      fprintf(stderr, "  not spoken: %.*s\n", (int)size, line);
      ++failures;
    }
    ++spoken;
  }
  fclose(file);
  SPEECH_CHECK(spoken == 10);
}

typedef struct {
  const char* name;
  void (*run)(void);
} TestCase;

static const TestCase kTests[] = {
    {"a sentence is spoken the same every time", ASentenceIsSpokenTheSameEveryTime},
    {"other bytes are spaces", OtherBytesAreSpaces},
    {"bad or empty requests", BadOrEmptyRequests},
    {"every story opening is spoken", EveryStoryOpeningIsSpoken},
};

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: anet_micro_speech_tests <story openings file>\n");
    return 2;
  }
  openings_path = argv[1];
  for (size_t index = 0; index < sizeof(kTests) / sizeof(kTests[0]); ++index) {
    const int before = failures;
    kTests[index].run();
    printf("%s %s\n", failures == before ? "ok  " : "FAIL", kTests[index].name);
  }
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
