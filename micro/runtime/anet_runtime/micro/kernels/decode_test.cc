#include <array>
#include <cstdint>
#include <initializer_list>

#include "anet_runtime/micro/kernels/decode_state.h"
#include "anet_runtime/micro/kernels/decode_test_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace {

//
// LUT test data
//
constexpr int kBitWidthLUT = 2;

constexpr int8_t kAncillaryDataLUT0[] = {1, 2, 3, 4};
constexpr int16_t kAncillaryDataLUT1[] = {5, 6, 7, 8};

constexpr uint8_t kDcmLUT0[anet_runtime::DecodeState::kDcmSizeInBytes] = {
    anet_runtime::DecodeState::kDcmTypeLUT,  // type: LUT
    1,                                 // DCM version: 1
    0,                                 // reserved
    0,                                 // reserved
    1,                                 // LUT version: 1
    kBitWidthLUT,                      // Parameters: bit-width 2
    std::size(kAncillaryDataLUT0),     // channel stride
};

constexpr uint8_t kDcmLUT1[anet_runtime::DecodeState::kDcmSizeInBytes] = {
    anet_runtime::DecodeState::kDcmTypeLUT,  // type: LUT
    1,                                 // DCM version: 1
    0,                                 // reserved
    0,                                 // reserved
    1,                                 // LUT version: 1
    kBitWidthLUT,                      // Parameters: bit-width 2
    std::size(kAncillaryDataLUT1),     // channel stride
};

// Align the tensor data the same as a Buffer in the AnetRuntime schema.
// The encoded bitstring consists of fixed bit width groups (indices), each
// group representing an offset into the <value_table> (kAncillaryDataLUTx). The
// bitstring is in big-endian byte order with the most significant bit first.  A
// bitstring is padded on the end, to the next byte boundary, with zero bits.
alignas(16) const uint8_t kEncodedLUT[] = {0x1B, 0xE4};

// Tensor shapes as AnetRuntimeIntArray
constexpr int kOutputShapeLUT[] = {3, 1, 2, 4};
constexpr int kEncodedShapeLUT[] = {1, sizeof(kEncodedLUT)};

constexpr int8_t kExpectLUT0[] = {1, 2, 3, 4, 4, 3, 2, 1};
constexpr int16_t kExpectLUT1[] = {5, 6, 7, 8, 8, 7, 6, 5};

//
// Custom DECODE test data
//
constexpr int kDecodeTypeCustom = 200;

constexpr int8_t kAncillaryDataCustom[] = {0x42};

constexpr uint8_t kDcmCustom[anet_runtime::DecodeState::kDcmSizeInBytes] = {
    kDecodeTypeCustom,  // type: custom
    1,                  // DCM version: 1
};

// Align the tensor data the same as a Buffer in the AnetRuntime schema
alignas(16) const uint8_t kEncodedCustom[] = {0x42, 0x43, 0x40, 0x46,
                                              0x4A, 0x52, 0x62, 0x02};

// Tensor shapes as AnetRuntimeIntArray
constexpr int kOutputShapeCustom[] = {1, 8};
constexpr int kEncodedShapeCustom[] = {1, sizeof(kEncodedCustom)};

constexpr int8_t kExpectCustom[] = {0x00, 0x01, 0x02, 0x04,
                                    0x08, 0x10, 0x20, 0x40};

class DecodeStateCustom : public anet_runtime::DecodeState {
 public:
  DecodeStateCustom() = delete;

  DecodeStateCustom(const AnetRuntimeContext* context,
                    anet_runtime::MicroProfilerInterface* profiler)
      : DecodeState(context, profiler) {}

  AnetRuntimeStatus Setup(const AnetRuntimeTensor& input, const AnetRuntimeTensor& ancillary,
                     const AnetRuntimeTensor& output) override {
    return kAnetRuntimeOk;
  }

  AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                      const AnetRuntimeEvalTensor& ancillary,
                      const AnetRuntimeEvalTensor& output) override {
    const uint8_t* inp = anet_runtime::micro::GetTensorData<uint8_t>(&input);
    ANET_RUNTIME_ENSURE(const_cast<AnetRuntimeContext*>(context_), inp != nullptr);
    uint8_t* outp = anet_runtime::micro::GetTensorData<uint8_t>(
        const_cast<AnetRuntimeEvalTensor*>(&output));
    ANET_RUNTIME_ENSURE(const_cast<AnetRuntimeContext*>(context_), outp != nullptr);
    const uint8_t* vp = anet_runtime::micro::GetTensorData<uint8_t>(&ancillary);
    ANET_RUNTIME_ENSURE(const_cast<AnetRuntimeContext*>(context_), vp != nullptr);
    vp += kDcmSizeInBytes;

    // simple XOR de-obfuscation
    std::transform(inp, inp + input.dims->data[0], outp,
                   [vp](uint8_t i) { return i ^ *vp; });

    return kAnetRuntimeOk;
  }

  static DecodeState* CreateDecodeStateCustom(
      const anet_runtime::MicroContext::CustomDecodeRegistration& registration,
      const AnetRuntimeContext& context, anet_runtime::MicroProfilerInterface* profiler) {
    alignas(DecodeStateCustom) static uint8_t buffer[sizeof(DecodeStateCustom)];
    DecodeState* instance = new (buffer) DecodeStateCustom(&context, profiler);
    return instance;
  }

 protected:
  ~DecodeStateCustom() override = default;

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace

using anet_runtime::testing::AncillaryData;
using anet_runtime::testing::TensorInDatum;
using anet_runtime::testing::TensorOutDatum;

TEST(DecodeTest, DecodeSingleTensorLUT) {
  // Align the tensor data the same as a Buffer in the AnetRuntime schema
  alignas(16) int8_t output_data[std::size(kExpectLUT0)] = {};
  alignas(16) const AncillaryData<int8_t, std::size(kAncillaryDataLUT0)>
      kAncillaryData = {{kDcmLUT0}, {kAncillaryDataLUT0}};

  constexpr int kAncillaryShapeLUT[] = {1, sizeof(kAncillaryData)};

  const AnetRuntimeIntArray* const encoded_dims =
      anet_runtime::testing::IntArrayFromInts(kEncodedShapeLUT);
  static const TensorInDatum tid_encode = {
      kEncodedLUT,
      *encoded_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> encodes = {
      &tid_encode,
  };

  const AnetRuntimeIntArray* const ancillary_dims =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeLUT);
  static const TensorInDatum tid_ancillary = {
      &kAncillaryData,
      *ancillary_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> ancillaries = {
      &tid_ancillary};

  const AnetRuntimeIntArray* const output_dims =
      anet_runtime::testing::IntArrayFromInts(kOutputShapeLUT);
  constexpr int kOutputZeroPointsData[] = {0};
  const AnetRuntimeIntArray* const kOutputZeroPoints =
      anet_runtime::testing::IntArrayFromInts(kOutputZeroPointsData);
  const AnetRuntimeFloatArray kOutputScales = {kOutputZeroPoints->size};
  static const TensorOutDatum tod = {
      output_data, *output_dims, kAnetRuntimeInt8, kOutputScales, *kOutputZeroPoints,
      0,           {},
  };
  static constexpr std::initializer_list<const TensorOutDatum*> outputs = {
      &tod};

  const std::initializer_list<const void*> expected = {kExpectLUT0};

  anet_runtime::testing::TestDecode<encodes.size() + ancillaries.size(),
                              outputs.size()>(
      encodes, ancillaries, outputs, expected, anet_runtime::Register_DECODE());
}

TEST(DecodeTest, DecodeTwoTensorsLUT) {
  // Align the tensor data the same as a Buffer in the AnetRuntime schema
  alignas(16) int8_t output_data0[std::size(kExpectLUT0)] = {};
  alignas(16) int16_t output_data1[std::size(kExpectLUT1)] = {};
  alignas(16) const AncillaryData<int8_t, std::size(kAncillaryDataLUT0)>
      kAncillaryData0 = {{kDcmLUT0}, {kAncillaryDataLUT0}};
  alignas(16) const AncillaryData<int16_t, std::size(kAncillaryDataLUT1)>
      kAncillaryData1 = {{kDcmLUT1}, {kAncillaryDataLUT1}};

  constexpr int kAncillaryShapeLUT0[] = {1, sizeof(kAncillaryData0)};
  constexpr int kAncillaryShapeLUT1[] = {1, sizeof(kAncillaryData1)};

  const AnetRuntimeIntArray* const encoded_dims =
      anet_runtime::testing::IntArrayFromInts(kEncodedShapeLUT);
  static const TensorInDatum tid_encode0 = {
      kEncodedLUT,
      *encoded_dims,
  };
  static const TensorInDatum tid_encode1 = {
      kEncodedLUT,
      *encoded_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> encodes = {
      &tid_encode0, &tid_encode1};

  const AnetRuntimeIntArray* const ancillary_dims0 =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeLUT0);
  static const TensorInDatum tid_ancillary0 = {
      &kAncillaryData0,
      *ancillary_dims0,
  };
  const AnetRuntimeIntArray* const ancillary_dims1 =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeLUT1);
  static const TensorInDatum tid_ancillary1 = {
      &kAncillaryData1,
      *ancillary_dims1,
  };
  static constexpr std::initializer_list<const TensorInDatum*> ancillaries = {
      &tid_ancillary0, &tid_ancillary1};

  const AnetRuntimeIntArray* const output_dims =
      anet_runtime::testing::IntArrayFromInts(kOutputShapeLUT);
  constexpr int kOutputZeroPointsData[] = {1, 0};
  const AnetRuntimeIntArray* const kOutputZeroPoints =
      anet_runtime::testing::IntArrayFromInts(kOutputZeroPointsData);
  const AnetRuntimeFloatArray kOutputScales = {kOutputZeroPoints->size};
  static const TensorOutDatum tod0 = {
      output_data0,
      *output_dims,
      kAnetRuntimeInt8,
      kOutputScales,
      *kOutputZeroPoints,
      0,
      {},
  };
  static const TensorOutDatum tod1 = {
      output_data1,
      *output_dims,
      kAnetRuntimeInt16,
      kOutputScales,
      *kOutputZeroPoints,
      0,
      {},
  };
  static constexpr std::initializer_list<const TensorOutDatum*> outputs = {
      &tod0, &tod1};

  const std::initializer_list<const void*> expected = {kExpectLUT0,
                                                       kExpectLUT1};

  anet_runtime::testing::TestDecode<encodes.size() + ancillaries.size(),
                              outputs.size()>(
      encodes, ancillaries, outputs, expected, anet_runtime::Register_DECODE());
}

TEST(DecodeTest, DecodeWithAltDecompressionMemory) {
  // Align the tensor data the same as a Buffer in the AnetRuntime schema
  alignas(16) int8_t output_data[std::size(kExpectLUT0)] = {};
  alignas(16) const AncillaryData<int8_t, std::size(kAncillaryDataLUT0)>
      kAncillaryData = {{kDcmLUT0}, {kAncillaryDataLUT0}};

  constexpr int kAncillaryShapeLUT[] = {1, sizeof(kAncillaryData)};

  const AnetRuntimeIntArray* const encoded_dims =
      anet_runtime::testing::IntArrayFromInts(kEncodedShapeLUT);
  static const TensorInDatum tid_encode = {
      kEncodedLUT,
      *encoded_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> encodes = {
      &tid_encode,
  };

  const AnetRuntimeIntArray* const ancillary_dims =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeLUT);
  static const TensorInDatum tid_ancillary = {
      &kAncillaryData,
      *ancillary_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> ancillaries = {
      &tid_ancillary};

  const AnetRuntimeIntArray* const output_dims =
      anet_runtime::testing::IntArrayFromInts(kOutputShapeLUT);
  constexpr int kOutputZeroPointsData[] = {0};
  const AnetRuntimeIntArray* const kOutputZeroPoints =
      anet_runtime::testing::IntArrayFromInts(kOutputZeroPointsData);
  const AnetRuntimeFloatArray kOutputScales = {kOutputZeroPoints->size};
  static const TensorOutDatum tod = {
      nullptr,  // using alternate decompression memory
      *output_dims, kAnetRuntimeInt8, kOutputScales, *kOutputZeroPoints, 0, {},
  };
  static constexpr std::initializer_list<const TensorOutDatum*> outputs = {
      &tod};

  const std::initializer_list<const void*> expected = {kExpectLUT0};

  std::initializer_list<anet_runtime::MicroContext::AlternateMemoryRegion> amr = {
      {output_data, sizeof(output_data)}};

  anet_runtime::testing::TestDecode<encodes.size() + ancillaries.size(),
                              outputs.size()>(
      encodes, ancillaries, outputs, expected, anet_runtime::Register_DECODE(), &amr);
}

TEST(DecodeTest, DecodeWithCustomRegistration) {
  // Align the tensor data the same as a Buffer in the AnetRuntime schema
  alignas(16) int8_t output_data[std::size(kExpectCustom)] = {};
  alignas(16) const AncillaryData<int8_t, std::size(kAncillaryDataCustom)>
      kAncillaryData = {{kDcmCustom}, {kAncillaryDataCustom}};

  constexpr int kAncillaryShapeCustom[] = {1, sizeof(kAncillaryData)};

  const AnetRuntimeIntArray* const encoded_dims =
      anet_runtime::testing::IntArrayFromInts(kEncodedShapeCustom);
  static const TensorInDatum tid_encode = {
      kEncodedCustom,
      *encoded_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> encodes = {
      &tid_encode,
  };

  const AnetRuntimeIntArray* const ancillary_dims =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeCustom);
  static const TensorInDatum tid_ancillary = {
      &kAncillaryData,
      *ancillary_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> ancillaries = {
      &tid_ancillary};

  const AnetRuntimeIntArray* const output_dims =
      anet_runtime::testing::IntArrayFromInts(kOutputShapeCustom);
  constexpr int kOutputZeroPointsData[] = {0};
  const AnetRuntimeIntArray* const kOutputZeroPoints =
      anet_runtime::testing::IntArrayFromInts(kOutputZeroPointsData);
  const AnetRuntimeFloatArray kOutputScales = {kOutputZeroPoints->size};
  static const TensorOutDatum tod = {
      output_data, *output_dims, kAnetRuntimeInt8, kOutputScales, *kOutputZeroPoints,
      0,           {},
  };
  static constexpr std::initializer_list<const TensorOutDatum*> outputs = {
      &tod};

  const std::initializer_list<const void*> expected = {kExpectCustom};

  const std::initializer_list<anet_runtime::MicroContext::CustomDecodeRegistration>
      cdr = {{
          DecodeStateCustom::CreateDecodeStateCustom,
          kDecodeTypeCustom,
      }};

  anet_runtime::testing::TestDecode<encodes.size() + ancillaries.size(),
                              outputs.size()>(
      encodes, ancillaries, outputs, expected, anet_runtime::Register_DECODE(),
      nullptr, &cdr);
}

TEST(DecodeTest, DecodeWithCustomMismatchedRegistration) {
  // Align the tensor data the same as a Buffer in the AnetRuntime schema
  alignas(16) int8_t output_data[std::size(kExpectCustom)] = {};
  alignas(16) const AncillaryData<int8_t, std::size(kAncillaryDataCustom)>
      kAncillaryData = {{kDcmCustom}, {kAncillaryDataCustom}};

  constexpr int kAncillaryShapeCustom[] = {1, sizeof(kAncillaryData)};

  const AnetRuntimeIntArray* const encoded_dims =
      anet_runtime::testing::IntArrayFromInts(kEncodedShapeCustom);
  static const TensorInDatum tid_encode = {
      kEncodedCustom,
      *encoded_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> encodes = {
      &tid_encode,
  };

  const AnetRuntimeIntArray* const ancillary_dims =
      anet_runtime::testing::IntArrayFromInts(kAncillaryShapeCustom);
  static const TensorInDatum tid_ancillary = {
      &kAncillaryData,
      *ancillary_dims,
  };
  static constexpr std::initializer_list<const TensorInDatum*> ancillaries = {
      &tid_ancillary};

  const AnetRuntimeIntArray* const output_dims =
      anet_runtime::testing::IntArrayFromInts(kOutputShapeCustom);
  constexpr int kOutputZeroPointsData[] = {0};
  const AnetRuntimeIntArray* const kOutputZeroPoints =
      anet_runtime::testing::IntArrayFromInts(kOutputZeroPointsData);
  const AnetRuntimeFloatArray kOutputScales = {kOutputZeroPoints->size};
  static const TensorOutDatum tod = {
      output_data, *output_dims, kAnetRuntimeInt8, kOutputScales, *kOutputZeroPoints,
      0,           {},
  };
  static constexpr std::initializer_list<const TensorOutDatum*> outputs = {
      &tod};

  const std::initializer_list<const void*> expected = {kExpectCustom};

  const std::initializer_list<anet_runtime::MicroContext::CustomDecodeRegistration>
      cdr = {{
          DecodeStateCustom::CreateDecodeStateCustom,
          kDecodeTypeCustom + 1,
      }};

  anet_runtime::testing::TestDecode<encodes.size() + ancillaries.size(),
                              outputs.size()>(
      encodes, ancillaries, outputs, expected, anet_runtime::Register_DECODE(),
      nullptr, &cdr, kAnetRuntimeError);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
