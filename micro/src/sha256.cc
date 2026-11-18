#include "sha256.h"

#include <cstring>

namespace anet_micro {
namespace {

constexpr size_t kBlockBytes = 64;
constexpr size_t kLengthFieldBytes = 8;

constexpr uint32_t kRoundConstants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};

constexpr uint32_t kInitialHash[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

uint32_t RotateRight(uint32_t value, unsigned int bits) {
  return (value >> bits) | (value << (32u - bits));
}

uint32_t ReadBigEndian32(const uint8_t* bytes) {
  return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
         (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

void WriteBigEndian32(uint32_t value, uint8_t* bytes) {
  bytes[0] = static_cast<uint8_t>(value >> 24);
  bytes[1] = static_cast<uint8_t>(value >> 16);
  bytes[2] = static_cast<uint8_t>(value >> 8);
  bytes[3] = static_cast<uint8_t>(value);
}

void CompressBlock(uint32_t hash[8], const uint8_t block[kBlockBytes]) {
  uint32_t schedule[64];
  for (size_t word = 0; word < 16; ++word) {
    schedule[word] = ReadBigEndian32(block + word * 4);
  }
  for (size_t word = 16; word < 64; ++word) {
    const uint32_t previous_15 = schedule[word - 15];
    const uint32_t previous_2 = schedule[word - 2];
    const uint32_t sigma0 =
        RotateRight(previous_15, 7) ^ RotateRight(previous_15, 18) ^ (previous_15 >> 3);
    const uint32_t sigma1 =
        RotateRight(previous_2, 17) ^ RotateRight(previous_2, 19) ^ (previous_2 >> 10);
    schedule[word] = schedule[word - 16] + sigma0 + schedule[word - 7] + sigma1;
  }

  uint32_t a = hash[0];
  uint32_t b = hash[1];
  uint32_t c = hash[2];
  uint32_t d = hash[3];
  uint32_t e = hash[4];
  uint32_t f = hash[5];
  uint32_t g = hash[6];
  uint32_t h = hash[7];
  for (size_t round = 0; round < 64; ++round) {
    const uint32_t big_sigma1 = RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t temporary1 = h + big_sigma1 + choice + kRoundConstants[round] + schedule[round];
    const uint32_t big_sigma0 = RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temporary2 = big_sigma0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  hash[0] += a;
  hash[1] += b;
  hash[2] += c;
  hash[3] += d;
  hash[4] += e;
  hash[5] += f;
  hash[6] += g;
  hash[7] += h;
}

}  // namespace

void Sha256(const uint8_t* data, size_t size, uint8_t digest[kSha256DigestBytes]) {
  uint32_t hash[8];
  std::memcpy(hash, kInitialHash, sizeof(hash));

  const size_t whole_blocks = size / kBlockBytes;
  for (size_t block = 0; block < whole_blocks; ++block) {
    CompressBlock(hash, data + block * kBlockBytes);
  }

  // The tail holds the remaining bytes, the 0x80 marker and the message length in bits; it is
  // one block, or two when fewer than nine bytes are left for the marker and the length.
  uint8_t tail[2 * kBlockBytes] = {};
  const size_t remaining = size - whole_blocks * kBlockBytes;
  if (remaining > 0) {
    std::memcpy(tail, data + whole_blocks * kBlockBytes, remaining);
  }
  tail[remaining] = 0x80;
  const size_t tail_bytes =
      (remaining + 1 + kLengthFieldBytes <= kBlockBytes) ? kBlockBytes : 2 * kBlockBytes;
  const uint64_t length_in_bits = static_cast<uint64_t>(size) * 8u;
  for (size_t byte = 0; byte < kLengthFieldBytes; ++byte) {
    tail[tail_bytes - 1 - byte] = static_cast<uint8_t>(length_in_bits >> (8 * byte));
  }
  for (size_t offset = 0; offset < tail_bytes; offset += kBlockBytes) {
    CompressBlock(hash, tail + offset);
  }

  for (size_t word = 0; word < 8; ++word) {
    WriteBigEndian32(hash[word], digest + word * 4);
  }
}

}  // namespace anet_micro
