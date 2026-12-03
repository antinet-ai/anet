#include "fixtures.h"

#include <cstring>

#include "check.h"

namespace anet_micro_test {
namespace {

ANET_MICRO_LARGE_BUFFER alignas(16) uint8_t arena[kArenaBytes];
ANET_MICRO_LARGE_BUFFER alignas(16) uint8_t model_copy[kModelCopyBytes];

constexpr size_t kBitmapHeaderBytes = 54;

uint32_t ReadLittleEndian32(const uint8_t* bytes) {
  return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}

uint16_t ReadLittleEndian16(const uint8_t* bytes) {
  return static_cast<uint16_t>(bytes[0] | (bytes[1] << 8));
}

}  // namespace

uint8_t* Arena() { return arena; }

#if defined(ANET_MICRO_TEST_SMALL_RAM)
const uint8_t* LoadCheckModel() { return anet_test_speech_model; }
size_t LoadCheckModelSize() { return anet_test_speech_model_size; }
#else
const uint8_t* LoadCheckModel() { return anet_test_person_model; }
size_t LoadCheckModelSize() { return anet_test_person_model_size; }
#endif

uint8_t* LoadCheckModelCopy() {
  if (LoadCheckModelSize() > kModelCopyBytes) {
    return nullptr;
  }
  std::memcpy(model_copy, LoadCheckModel(), LoadCheckModelSize());
  return model_copy;
}

anet_micro_status LoadModel(const uint8_t* model_bytes, size_t model_size, anet_micro_model** model,
                            anet_micro_failure* failure) {
  return anet_micro_load(model_bytes, model_size, arena, kArenaBytes, model, failure);
}

bool DecodeTestImage(const uint8_t* bitmap, size_t bitmap_size,
                     int8_t pixels[kImageSide * kImageSide]) {
  if (bitmap_size < kBitmapHeaderBytes || bitmap[0] != 'B' || bitmap[1] != 'M') {
    return false;
  }
  const uint32_t pixel_offset = ReadLittleEndian32(bitmap + 10);
  const int32_t width = static_cast<int32_t>(ReadLittleEndian32(bitmap + 18));
  const int32_t height = static_cast<int32_t>(ReadLittleEndian32(bitmap + 22));
  const uint16_t bits_per_pixel = ReadLittleEndian16(bitmap + 28);
  const size_t row_bytes = kImageSide;  // 96 bytes is already a multiple of 4, so no padding.
  if (width != static_cast<int32_t>(kImageSide) || bits_per_pixel != 8 ||
      (height != static_cast<int32_t>(kImageSide) && height != -static_cast<int32_t>(kImageSide)) ||
      pixel_offset + row_bytes * kImageSide > bitmap_size) {
    return false;
  }
  // A positive height stores the bottom row first. The model takes the grayscale byte as a
  // signed value, exactly as the bytes are laid out.
  const bool bottom_row_first = height > 0;
  for (size_t row = 0; row < kImageSide; ++row) {
    const size_t stored_row = bottom_row_first ? kImageSide - 1 - row : row;
    std::memcpy(pixels + row * kImageSide, bitmap + pixel_offset + stored_row * row_bytes,
                row_bytes);
  }
  return true;
}

}  // namespace anet_micro_test
