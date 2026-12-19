// Test validity of the flatbuffer schema and illustrate use of the flatbuffer
// machinery with C++.

#include "anet_runtime/micro/compression/metadata_generated.h"
#include "anet_runtime/micro/hexdump.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/span.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

using anet_runtime::micro::compression::LutTensor;
using anet_runtime::micro::compression::LutTensorT;
using anet_runtime::micro::compression::Metadata;
using anet_runtime::micro::compression::MetadataT;
using anet_runtime::micro::compression::Subgraph;
using anet_runtime::micro::compression::SubgraphT;

namespace {

struct ExpectedLutTensor {
  int tensor;
  unsigned value_buffer;
  int index_bitwidth;
};

constexpr ExpectedLutTensor kExpected0 = {63, 128, 2};

constexpr ExpectedLutTensor kExpected1 = {64, 129, 4};

bool operator==(const ExpectedLutTensor& a, const LutTensor& b) {
  return a.tensor == b.tensor() && a.value_buffer == b.value_buffer() &&
         a.index_bitwidth == b.index_bitwidth();
}

constexpr unsigned kExpectedSchemaVersion = 1;

}  // end anonymous namespace

TEST(MetadataTest, ReadbackEqualsWrite) {
  // Create these objects on the stack and copy them into the subgraph's vector,
  // so they can be compared later to what is read from the flatbuffer.
  LutTensorT lut_tensor0;
  lut_tensor0.tensor = kExpected0.tensor;
  lut_tensor0.value_buffer = kExpected0.value_buffer;
  lut_tensor0.index_bitwidth = kExpected0.index_bitwidth;

  LutTensorT lut_tensor1;
  lut_tensor1.tensor = kExpected1.tensor;
  lut_tensor1.value_buffer = kExpected1.value_buffer;
  lut_tensor1.index_bitwidth = kExpected1.index_bitwidth;

  auto subgraph0 = std::make_unique<SubgraphT>();
  subgraph0->lut_tensors.push_back(std::make_unique<LutTensorT>(lut_tensor0));
  subgraph0->lut_tensors.push_back(std::make_unique<LutTensorT>(lut_tensor1));

  auto metadata = std::make_unique<MetadataT>();
  metadata->subgraphs.push_back(std::move(subgraph0));

  flatbuffers::FlatBufferBuilder builder;
  auto root = Metadata::Pack(builder, metadata.get());
  builder.Finish(root);
  auto flatbuffer = anet_runtime::Span<const uint8_t>{
      reinterpret_cast<const uint8_t*>(builder.GetBufferPointer()),
      builder.GetSize()};
  const Metadata* read_metadata =
      anet_runtime::micro::compression::GetMetadata(flatbuffer.data());
  const Subgraph* read_subgraph0 = read_metadata->subgraphs()->Get(0);
  const LutTensor* read_lut_tensor0 = read_subgraph0->lut_tensors()->Get(0);
  const LutTensor* read_lut_tensor1 = read_subgraph0->lut_tensors()->Get(1);
  EXPECT_TRUE(kExpected0 == *read_lut_tensor0);
  EXPECT_TRUE(kExpected1 == *read_lut_tensor1);

  EXPECT_EQ(read_metadata->schema_version(), kExpectedSchemaVersion);

  // Print representation of the binary flatbuffer for debugging purposes.
  anet_runtime::hexdump(flatbuffer);
  MicroPrintf("length: %i", flatbuffer.size());
}

ANET_RUNTIME_MICRO_TESTS_MAIN
