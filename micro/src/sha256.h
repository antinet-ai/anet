#ifndef ANET_MICRO_SHA256_H
#define ANET_MICRO_SHA256_H

#include <cstddef>
#include <cstdint>

namespace anet_micro {

constexpr size_t kSha256DigestBytes = 32;

// SHA-256 as defined in FIPS 180-4, over one contiguous buffer.
void Sha256(const uint8_t* data, size_t size, uint8_t digest[kSha256DigestBytes]);

}  // namespace anet_micro

#endif
