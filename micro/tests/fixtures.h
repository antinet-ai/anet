#ifndef ANET_MICRO_TESTS_FIXTURES_H
#define ANET_MICRO_TESTS_FIXTURES_H

#include <cstddef>
#include <cstdint>

#include "anet_micro.h"

// Embedded at build time from the runtime's examples (cmake/embed_file.cmake): person detection,
// or on a board whose RAM cannot hold its arena (ANET_MICRO_TEST_SMALL_RAM, specs/0132 F4-4) the
// speech CNN instead.
extern const uint8_t anet_test_speech_model[];
extern const size_t anet_test_speech_model_size;
extern const uint8_t anet_test_person_model[];
extern const size_t anet_test_person_model_size;
extern const uint8_t anet_test_person_image[];
extern const size_t anet_test_person_image_size;
extern const uint8_t anet_test_no_person_image[];
extern const size_t anet_test_no_person_image_size;

namespace anet_micro_test {

#if defined(ANET_MICRO_TEST_SMALL_RAM)
constexpr size_t kArenaBytes = 32 * 1024;
constexpr size_t kModelCopyBytes = 20 * 1024;
#else
constexpr size_t kArenaBytes = 200 * 1024;
constexpr size_t kModelCopyBytes = 320 * 1024;
#endif
constexpr size_t kImageSide = 96;

uint8_t* Arena();

// The model the load checks read: person detection, or the speech CNN on a small board.
const uint8_t* LoadCheckModel();
size_t LoadCheckModelSize();

// A writable copy of LoadCheckModel() for tests that damage it.
uint8_t* LoadCheckModelCopy();

// Loads model bytes into Arena().
anet_micro_status LoadModel(const uint8_t* model_bytes, size_t model_size, anet_micro_model** model,
                            anet_micro_failure* failure);

// Reads an 8-bit grayscale bitmap of kImageSide by kImageSide pixels, top row first, the way
// the model was trained to see it.
bool DecodeTestImage(const uint8_t* bitmap, size_t bitmap_size,
                     int8_t pixels[kImageSide * kImageSide]);

}  // namespace anet_micro_test

#endif
