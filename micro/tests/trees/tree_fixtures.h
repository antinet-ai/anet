// The specs/0081 tree fixtures as micro tree files, with their inputs and anet-trees' raw and final
// answers as exact bit patterns (specs/0112, ES3-16). tree_fixtures_generated.cc is written by
// anet-trees' micro_fixtures test.
#ifndef ANET_MICRO_TESTS_TREE_FIXTURES_H
#define ANET_MICRO_TESTS_TREE_FIXTURES_H

#include <cstddef>
#include <cstdint>

namespace anet_micro_test {

struct TreeFixture {
  const char* name;
  const uint8_t* file;
  const size_t* file_size;
  uint32_t precision_bits;
  uint64_t rows;
  uint32_t feature_count;
  uint64_t outputs_per_row;
  // Each value's bits: a float's in the low 32 bits, a double's in all 64.
  const uint64_t* input;
  const uint64_t* raw;
  const uint64_t* output;
};

extern const TreeFixture kTreeFixtures[];
extern const size_t kTreeFixtureCount;

}  // namespace anet_micro_test

#endif
