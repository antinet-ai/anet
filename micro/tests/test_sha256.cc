#include <cstring>

#include "check.h"
#include "sha256.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

bool DigestOfTextIs(const char* text, size_t size, const char* expected_hex) {
  uint8_t expected[32];
  ParseHexDigest(expected_hex, expected);
  uint8_t actual[32];
  anet_micro::Sha256(reinterpret_cast<const uint8_t*>(text), size, actual);
  return BytesEqual(actual, expected, sizeof(actual));
}

constexpr size_t kMillion = 1000000;
ANET_MICRO_LARGE_BUFFER uint8_t million_letters[kMillion];

}  // namespace

// The examples of FIPS 180-4 (one block, empty, two blocks of 448 bits, 896 bits).
void Sha256MatchesTheStandardExamples() {
  ANET_CHECK(DigestOfTextIs("abc", 3,
                            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
  ANET_CHECK(DigestOfTextIs("", 0,
                            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
  const char* two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  ANET_CHECK(DigestOfTextIs(two_blocks, std::strlen(two_blocks),
                            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
  const char* longer =
      "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqr"
      "lmnopqrsmnopqrstnopqrstu";
  ANET_CHECK(DigestOfTextIs(longer, std::strlen(longer),
                            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));
}

// Lengths on each side of the point where the length field no longer fits in the last block.
void Sha256HandlesEveryPaddingBoundary() {
  char letters[119];
  std::memset(letters, 'a', sizeof(letters));
  ANET_CHECK(DigestOfTextIs(letters, 55,
                            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"));
  ANET_CHECK(DigestOfTextIs(letters, 56,
                            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"));
  ANET_CHECK(DigestOfTextIs(letters, 63,
                            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"));
  ANET_CHECK(DigestOfTextIs(letters, 64,
                            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"));
  ANET_CHECK(DigestOfTextIs(letters, 65,
                            "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"));
  ANET_CHECK(DigestOfTextIs(letters, 119,
                            "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb"));
}

void Sha256OfAMillionBytes() {
  std::memset(million_letters, 'a', kMillion);
  ANET_CHECK(DigestOfTextIs(reinterpret_cast<const char*>(million_letters), kMillion,
                            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
}

}  // namespace anet_micro_test
