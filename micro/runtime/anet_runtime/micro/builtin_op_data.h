#ifndef ANET_RUNTIME_MICRO_BUILTIN_OP_DATA_H_
#define ANET_RUNTIME_MICRO_BUILTIN_OP_DATA_H_

// Synced with Antinet runtime:
// removed-link
//
// Keep all upstream op definitions (even if unused in ANET_MICRO_RUNTIME) for future usage,
// while adapting freely as needed for ANET_MICRO_RUNTIME.
// - Definitions live in `namespace anet_runtime::micro` (not `extern "C"`).
// - Add `using` aliases at the bottom of this file for any new types/enums.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "anet_runtime/micro/micro_common.h"

// AnetRuntimeReshapeParams can't have dynamic data so we fix the maximum possible
// number of dimensions.
#ifndef ANET_RUNTIME_RESHAPE_PARAMS_MAX_DIMENSION_COUNT
#define ANET_RUNTIME_RESHAPE_PARAMS_MAX_DIMENSION_COUNT 8
#endif
#ifndef ANET_RUNTIME_STABLEHLO_SCATTER_PARAMS_MAX_DIMENSION_COUNT
#define ANET_RUNTIME_STABLEHLO_SCATTER_PARAMS_MAX_DIMENSION_COUNT 8
#endif
#ifndef ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT
#define ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT 8
#endif
#ifndef ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT
#define ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT 8
#endif
#ifndef ANET_RUNTIME_STABLEHLO_PAD_PARAMS_MAX_DIMENSION_COUNT
#define ANET_RUNTIME_STABLEHLO_PAD_PARAMS_MAX_DIMENSION_COUNT 8
#endif
#ifndef ANET_RUNTIME_STABLEHLO_CASE_PARAMS_MAX_BRANCHES_COUNT
#define ANET_RUNTIME_STABLEHLO_CASE_PARAMS_MAX_BRANCHES_COUNT 20
#endif

#ifdef __cplusplus
namespace anet_runtime {
namespace micro {
#endif

// TODO(aselle): Consider using "if this then that" for testing.

// Useful placeholder to put in otherwise empty structs to avoid size warnings.
typedef struct {
  char dummy;
} EmptyStructPlaceholder;

// IMPORTANT: All new members of structs must be added at the end to ensure
// backwards compatibility.

// Possible padding types (for convolutions)
typedef enum {
  kAnetRuntimePaddingUnknown = 0,
  kAnetRuntimePaddingSame,
  kAnetRuntimePaddingValid,
} AnetRuntimePadding;

typedef enum {
  kAnetRuntimeMirrorPaddingUnknown = 0,
  kAnetRuntimeMirrorPaddingReflect,
  kAnetRuntimeMirrorPaddingSymmetric,
} AnetRuntimeMirrorPaddingMode;

// TODO(b/130259536): We should move this out of builtin_op_data.
typedef struct {
  int width;
  int height;
  int width_offset;
  int height_offset;
} AnetRuntimePaddingValues;

typedef struct {
  AnetRuntimeMirrorPaddingMode mode;
} AnetRuntimeMirrorPaddingParams;

// Possible fused activation functions.
typedef enum {
  kAnetRuntimeActNone = 0,
  kAnetRuntimeActRelu,
  kAnetRuntimeActReluN1To1,  // min(max(-1, x), 1)
  kAnetRuntimeActRelu6,      // min(max(0, x), 6)
  kAnetRuntimeActTanh,
  kAnetRuntimeActSignBit,
  kAnetRuntimeActSigmoid,
} AnetRuntimeFusedActivation;

typedef struct {
  // Parameters for CONV_2D version 1.
  AnetRuntimePadding padding;
  int stride_width;
  int stride_height;
  AnetRuntimeFusedActivation activation;

  // Parameters for CONV_2D version 2.
  // Note: Version 2 supports dilation values not equal to 1.
  int dilation_width_factor;
  int dilation_height_factor;

  // Parameters for CONV_2D version 7 or above.
  // Used to determine the default value for the quantized bias.
  AnetRuntimeType quantized_bias_type;
} AnetRuntimeConvParams;

typedef struct {
  AnetRuntimePadding padding;
  int stride_width;
  int stride_height;
  int stride_depth;
  int dilation_width_factor;
  int dilation_height_factor;
  int dilation_depth_factor;
  AnetRuntimeFusedActivation activation;
} AnetRuntimeConv3DParams;

typedef AnetRuntimeConv3DParams AnetRuntimeConv3DTransposeParams;

typedef struct {
  AnetRuntimePadding padding;
  int stride_width;
  int stride_height;
  int filter_width;
  int filter_height;
  AnetRuntimeFusedActivation activation;
  struct {
    AnetRuntimePaddingValues padding;
  } computed;
} AnetRuntimePoolParams;

typedef struct {
  // Parameters for DepthwiseConv version 1 or above.
  AnetRuntimePadding padding;
  int stride_width;
  int stride_height;
  // `depth_multiplier` is redundant. It's used by CPU kernels in
  // reference framework 2.0 or below, but ignored in versions above.
  //
  // The information can be deduced from the shape of input and the shape of
  // weights. Since the AnetRuntimeConverter toolchain doesn't support partially
  // specified shapes, relying on `depth_multiplier` stops us from supporting
  // graphs with dynamic shape tensors.
  //
  // Note: Some of the delegates (e.g. NNAPI, GPU) are still relying on this
  // field.
  int depth_multiplier;
  AnetRuntimeFusedActivation activation;
  // Parameters for DepthwiseConv version 2 or above.
  int dilation_width_factor;
  int dilation_height_factor;
} AnetRuntimeDepthwiseConvParams;

typedef struct {
  int rank;
  AnetRuntimeFusedActivation activation;

  // Parameter for SVDF version 4.
  bool asymmetric_quantize_inputs;
} AnetRuntimeSVDFParams;

typedef struct {
  AnetRuntimeFusedActivation activation;

  // Parameter for RNN version 3.
  bool asymmetric_quantize_inputs;
} AnetRuntimeRNNParams;

typedef struct {
  bool time_major;
  AnetRuntimeFusedActivation activation;

  // Parameter for Sequence RNN version 3.
  bool asymmetric_quantize_inputs;
} AnetRuntimeSequenceRNNParams;

typedef struct {
  bool time_major;
  AnetRuntimeFusedActivation activation;
  bool merge_outputs;

  // Parameter for Bidirectional RNN version 3.
  bool asymmetric_quantize_inputs;
} AnetRuntimeBidirectionalSequenceRNNParams;

typedef enum {
  kAnetRuntimeFullyConnectedWeightsFormatDefault = 0,
  kAnetRuntimeFullyConnectedWeightsFormatShuffled4x16Int8 = 1,
} AnetRuntimeFullyConnectedWeightsFormat;

typedef struct {
  // Parameters for FullyConnected version 1 or above.
  AnetRuntimeFusedActivation activation;

  // Parameters for FullyConnected version 2 or above.
  AnetRuntimeFullyConnectedWeightsFormat weights_format;

  // Parameters for FullyConnected version 5 or above.
  // If set to true, then the number of dimensions in the input and the output
  // tensors are the same. Furthermore, all but the last dimension of the input
  // and output shapes will be equal.
  bool keep_num_dims;

  // Parameters for FullyConnected version 7 or above.
  // If set to true and the weights are quantized, then non constant inputs
  // are quantized at evaluation time with asymmetric quantization.
  bool asymmetric_quantize_inputs;

  // Parameters for FullyConnected version 10 or above.
  // Used to determine the default value for the quantized bias.
  AnetRuntimeType quantized_bias_type;

  // Parameters for FullyConnected version 15 or above.
  //
  // Opaque, flexbuffers-encoded description of a non-standard quantization
  // contract; see `FullyConnectedOptions.quant_spec` in schema.fbs. Null when
  // the op uses standard FullyConnected quantization semantics.
  //
  // This points into the model's buffer and is only valid for as long as the
  // model is, in the same way as `AnetRuntimeNode::custom_initial_data`. It is not
  // owned by this struct.
  const uint8_t* quant_spec;
  int quant_spec_size;
} AnetRuntimeFullyConnectedParams;

typedef enum {
  kAnetRuntimeLshProjectionUnknown = 0,
  kAnetRuntimeLshProjectionSparse = 1,
  kAnetRuntimeLshProjectionDense = 2,
} AnetRuntimeLSHProjectionType;

typedef struct {
  AnetRuntimeLSHProjectionType type;
} AnetRuntimeLSHProjectionParams;

typedef struct {
  float beta;
} AnetRuntimeSoftmaxParams;

typedef struct {
  int axis;
  AnetRuntimeFusedActivation activation;
} AnetRuntimeConcatenationParams;

typedef struct {
  AnetRuntimeFusedActivation activation;
  // Parameter added for the version 4.
  bool pot_scale_int16;
} AnetRuntimeAddParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeSpaceToBatchNDParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeBatchToSpaceNDParams;

typedef struct {
  bool adj_x;
  bool adj_y;
  // Parameters for BatchMatMul version 4 or above.
  // If set to true and the weights are quantized, then non constant inputs
  // are quantized at evaluation time with asymmetric quantization.
  bool asymmetric_quantize_inputs;
} AnetRuntimeBatchMatMulParams;

typedef struct {
  AnetRuntimeFusedActivation activation;
} AnetRuntimeMulParams;

typedef struct {
  AnetRuntimeFusedActivation activation;
  // Parameter added for the version 5.
  bool pot_scale_int16;
} AnetRuntimeSubParams;

typedef struct {
  AnetRuntimeFusedActivation activation;
} AnetRuntimeDivParams;

typedef struct {
  AnetRuntimeFusedActivation activation;
} AnetRuntimeL2NormParams;

typedef struct {
  int radius;
  float bias;
  float alpha;
  float beta;
} AnetRuntimeLocalResponseNormParams;

typedef enum {
  kAnetRuntimeLSTMFullKernel = 0,
  kAnetRuntimeLSTMBasicKernel
} AnetRuntimeLSTMKernelType;

typedef struct {
  // Parameters for LSTM version 1.
  AnetRuntimeFusedActivation activation;
  float cell_clip;
  float proj_clip;

  // Parameters for LSTM version 2.
  // kAnetRuntimeLSTMBasicKernel is only supported in version 2 or above.
  AnetRuntimeLSTMKernelType kernel_type;

  // Parameters for LSTM version 4.
  bool asymmetric_quantize_inputs;
} AnetRuntimeLSTMParams;

typedef struct {
  // Parameters needed for the underlying LSTM.
  AnetRuntimeFusedActivation activation;
  float cell_clip;
  float proj_clip;

  // If set to true then the first dimension is time, otherwise batch.
  bool time_major;

  // Parameter for unidirectional sequence RNN version 3.
  bool asymmetric_quantize_inputs;

  // Parameter for unidirectional sequence RNN version 4.
  bool diagonal_recurrent_tensors;
} AnetRuntimeUnidirectionalSequenceLSTMParams;

typedef struct {
  // Parameters supported by version 1:
  // Parameters inherited for the LSTM kernel.
  AnetRuntimeFusedActivation activation;
  float cell_clip;
  float proj_clip;

  // If true, store the outputs of both directions in the first output.
  bool merge_outputs;

  // Parameters supported by version 2:
  // If set to true then the first dimension is time, otherwise batch.
  bool time_major;

  // Parameters supported by version 3:
  // If set to true, then hybrid ops use asymmetric quantization for inputs.
  bool asymmetric_quantize_inputs;
} AnetRuntimeBidirectionalSequenceLSTMParams;

typedef struct {
  bool align_corners;
  // half_pixel_centers assumes pixels are of half the actual dimensions, and
  // yields more accurate resizes. Corresponds to the same argument for the
  // original reference framework op in TF2.0.
  bool half_pixel_centers;
} AnetRuntimeResizeBilinearParams;

typedef struct {
  bool align_corners;
  bool half_pixel_centers;
} AnetRuntimeResizeNearestNeighborParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimePadParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimePadV2Params;

typedef struct {
  // These fields are only used in old models for backward compatibility.
  // In the current implementation, we use the 2nd input of the op as the shape,
  // and these fields are unused.
  int32_t shape[ANET_RUNTIME_RESHAPE_PARAMS_MAX_DIMENSION_COUNT];
  int num_dimensions;
} AnetRuntimeReshapeParams;

typedef struct {
  int ngram_size;
  int max_skip_size;
  bool include_all_ngrams;
} AnetRuntimeSkipGramParams;

typedef struct {
  int block_size;
} AnetRuntimeSpaceToDepthParams;

typedef struct {
  int block_size;
} AnetRuntimeDepthToSpaceParams;

typedef struct {
  AnetRuntimeType in_data_type;
  AnetRuntimeType out_data_type;
} AnetRuntimeCastParams;

typedef enum {
  kAnetRuntimeCombinerTypeSum = 0,
  kAnetRuntimeCombinerTypeMean = 1,
  kAnetRuntimeCombinerTypeSqrtn = 2,
} AnetRuntimeCombinerType;

typedef struct {
  AnetRuntimeCombinerType combiner;
} AnetRuntimeEmbeddingLookupSparseParams;

typedef struct {
  int axis;
  int batch_dims;
} AnetRuntimeGatherParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeTransposeParams;

typedef struct {
  bool keep_dims;
} AnetRuntimeReducerParams;

typedef struct {
  int num_splits;
} AnetRuntimeSplitParams;

typedef struct {
  int num_splits;
} AnetRuntimeSplitVParams;

typedef struct {
  // TODO(ahentz): We can't have dynamic data in this struct, at least not yet.
  // For now we will fix the maximum possible number of dimensions.
  int32_t squeeze_dims[8];
  int num_squeeze_dims;
} AnetRuntimeSqueezeParams;

typedef struct {
  int begin_mask;
  int end_mask;
  int ellipsis_mask;
  int new_axis_mask;
  int shrink_axis_mask;

  // Parameters supported by version 8:
  // If true, then the end tensor is an offset of the begin tensor.
  bool offset;
} AnetRuntimeStridedSliceParams;

typedef struct {
  AnetRuntimeType output_type;
} AnetRuntimeArgMaxParams;

typedef struct {
  AnetRuntimeType output_type;
} AnetRuntimeArgMinParams;

typedef struct {
  // Parameters supported by version 1:
  AnetRuntimePadding padding;
  int stride_width;
  int stride_height;

  // Parameters supported by version 4:
  AnetRuntimeFusedActivation activation;

  // Parameters for TransposeConv version 5 or above.
  // Used to determine the default value for the quantized bias.
  AnetRuntimeType quantized_bias_type;
} AnetRuntimeTransposeConvParams;

typedef struct {
  bool validate_indices;
} AnetRuntimeSparseToDenseParams;

typedef struct {
  AnetRuntimeType out_type;
} AnetRuntimeShapeParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeRankParams;

typedef struct {
  // Parameters supported by version 1:
  float min;
  float max;
  int num_bits;

  // Parameters supported by version 2:
  bool narrow_range;
} AnetRuntimeFakeQuantParams;

typedef struct {
  int values_count;
  int axis;
} AnetRuntimePackParams;

typedef struct {
  int axis;
} AnetRuntimeOneHotParams;

typedef struct {
  int num;
  int axis;
} AnetRuntimeUnpackParams;

typedef struct {
  float alpha;
} AnetRuntimeLeakyReluParams;

typedef struct {
  AnetRuntimeType index_out_type;
} AnetRuntimeUniqueParams;

typedef struct {
  int seq_dim;
  int batch_dim;
} AnetRuntimeReverseSequenceParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeMatrixDiagParams;

typedef struct {
  EmptyStructPlaceholder placeholder;
} AnetRuntimeMatrixSetDiagParams;

typedef struct {
  int then_subgraph_index;
  int else_subgraph_index;
} AnetRuntimeIfParams;

typedef struct {
  int cond_subgraph_index;
  int body_subgraph_index;
} AnetRuntimeWhileParams;

typedef struct {
  bool exclusive;
  bool reverse;
} AnetRuntimeCumsumParams;

typedef struct {
  int init_subgraph_index;
} AnetRuntimeCallOnceParams;

typedef struct {
  int table_id;
  AnetRuntimeType key_dtype;
  AnetRuntimeType value_dtype;
} AnetRuntimeHashtableParams;

typedef struct {
  const char* container;
  const char* shared_name;
} AnetRuntimeVarHandleParams;

typedef struct {
  int seed;
  int seed2;
} AnetRuntimeRandomParams;

typedef struct {
  int num_boundaries;
  // This points to the memory stored in the model (flatbuffer),
  // and is not owned.
  const float* boundaries;
} AnetRuntimeBucketizeParams;

typedef struct {
  bool approximate;
} AnetRuntimeGeluParams;

typedef struct {
  int64_t dimension;
} AnetRuntimeStablehloConcatenateParams;

typedef struct {
  // See the stablehlo spec for the explanation of the attributes:
  // https://github.com/openxla/stablehlo/blob/main/docs/spec.md#scatter
  bool indices_are_sorted;
  int64_t
      update_window_dims[ANET_RUNTIME_STABLEHLO_SCATTER_PARAMS_MAX_DIMENSION_COUNT];
  int num_update_window_dims;
  int64_t
      inserted_window_dims[ANET_RUNTIME_STABLEHLO_SCATTER_PARAMS_MAX_DIMENSION_COUNT];
  int num_inserted_window_dims;
  int64_t scatter_dims_to_operand_dims
      [ANET_RUNTIME_STABLEHLO_SCATTER_PARAMS_MAX_DIMENSION_COUNT];
  int num_scatter_dims_to_operand_dims;
  int64_t index_vector_dim;
  bool unique_indices;
  int update_computation_subgraph_index;
} AnetRuntimeStablehloScatterParams;

typedef enum {
  kAnetRuntimeRngAlgorithmUnknown = 0,
  // An algorithm auto-selected by the system according to device type.
  kAnetRuntimeRngAlgorithmDefault,
  // The Philox algorithm, as described in paper
  // ['Parallel Random Numbers: As Easy as 1, 2, 3']
  // (https://www.thesalmons.org/john/random123/papers/random123sc11.pdf)
  kAnetRuntimeRngAlgorithmPhilox,
  // The ThreeFry algorithm, as described in paper
  // ['Parallel Random Numbers: As Easy as 1, 2, 3']
  // (https://www.thesalmons.org/john/random123/papers/random123sc11.pdf)
  kAnetRuntimeRngAlgorithmThreefry,
} AnetRuntimeRngAlgorithm;

typedef struct {
  AnetRuntimeRngAlgorithm algorithm;
} AnetRuntimeStablehloRngBitGeneratorParams;

typedef struct {
  // See the stablehlo spec for the explanation of the attributes:
  // https://github.com/openxla/stablehlo/blob/main/docs/spec.md#gather
  int64_t offset_dims[ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT];
  int num_offset_dims;
  int64_t
      collapsed_slice_dims[ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT];
  int num_collapsed_slice_dims;
  int64_t start_index_map[ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT];
  int num_start_index_map;
  int64_t index_vector_dim;
  int64_t slice_sizes[ANET_RUNTIME_STABLEHLO_GATHER_PARAMS_MAX_DIMENSION_COUNT];
  int num_slice_sizes;
  bool indices_are_sorted;
} AnetRuntimeStablehloGatherParams;

typedef struct {
  // See the stablehlo spec for the explanation of the attributes:
  // https://github.com/openxla/stablehlo/blob/main/docs/spec.md#reduce_window
  int64_t window_dimensions
      [ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT];
  int64_t
      window_strides[ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT];
  int64_t
      base_dilations[ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT];
  int64_t window_dilations
      [ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT];
  int64_t
      padding[2 * ANET_RUNTIME_STABLEHLO_REDUCE_WINDOW_PARAMS_MAX_DIMENSION_COUNT];
  int body_subgraph_index;
} AnetRuntimeStablehloReduceWindowParams;

typedef enum AnetRuntimeReduceWindowFunction {
  AnetRuntimeReduceWindowFunctionUnsupported,
  AnetRuntimeReduceWindowFunctionAdd,
  AnetRuntimeReduceWindowFunctionMul,
  AnetRuntimeReduceWindowFunctionMin,
  AnetRuntimeReduceWindowFunctionMax,
  AnetRuntimeReduceWindowFunctionAll,
  AnetRuntimeReduceWindowFunctionAny
} AnetRuntimeReduceWindowFunction;

typedef struct {
  AnetRuntimeReduceWindowFunction reduce_function;
} AnetRuntimeReduceWindowParams;

typedef struct {
  // See the stablehlo spec for the explanation of the attributes:
  // https://github.com/openxla/stablehlo/blob/main/docs/spec.md#pad
  int64_t edge_padding_low[ANET_RUNTIME_STABLEHLO_PAD_PARAMS_MAX_DIMENSION_COUNT];
  int64_t edge_padding_high[ANET_RUNTIME_STABLEHLO_PAD_PARAMS_MAX_DIMENSION_COUNT];
  int64_t interior_padding[ANET_RUNTIME_STABLEHLO_PAD_PARAMS_MAX_DIMENSION_COUNT];
} AnetRuntimeStablehloPadParams;

typedef struct {
  const char* name;
  int32_t subgraph_index;
  int32_t version;
  const uint8_t* attributes;
  size_t attributes_size;
} AnetRuntimeStablehloCompositeParams;

typedef struct {
  // See the stablehlo spec for the explanation of the attributes:
  // https://github.com/openxla/stablehlo/blob/main/docs/spec.md#case
  int32_t
      branch_subgraph_indices[ANET_RUNTIME_STABLEHLO_CASE_PARAMS_MAX_BRANCHES_COUNT];
  uint32_t num_branches;
} AnetRuntimeStablehloCaseParams;

#ifdef __cplusplus
}  // namespace micro

using micro::EmptyStructPlaceholder;
using micro::kAnetRuntimeActNone;
using micro::kAnetRuntimeActRelu;
using micro::kAnetRuntimeActRelu6;
using micro::kAnetRuntimeActReluN1To1;
using micro::kAnetRuntimeActSigmoid;
using micro::kAnetRuntimeActSignBit;
using micro::kAnetRuntimeActTanh;
using micro::kAnetRuntimeCombinerTypeMean;
using micro::kAnetRuntimeCombinerTypeSqrtn;
using micro::kAnetRuntimeCombinerTypeSum;
using micro::kAnetRuntimeFullyConnectedWeightsFormatDefault;
using micro::kAnetRuntimeFullyConnectedWeightsFormatShuffled4x16Int8;
using micro::kAnetRuntimeLshProjectionDense;
using micro::kAnetRuntimeLshProjectionSparse;
using micro::kAnetRuntimeLshProjectionUnknown;
using micro::kAnetRuntimeLSTMBasicKernel;
using micro::kAnetRuntimeLSTMFullKernel;
using micro::kAnetRuntimeMirrorPaddingReflect;
using micro::kAnetRuntimeMirrorPaddingSymmetric;
using micro::kAnetRuntimeMirrorPaddingUnknown;
using micro::kAnetRuntimePaddingSame;
using micro::kAnetRuntimePaddingUnknown;
using micro::kAnetRuntimePaddingValid;
using micro::kAnetRuntimeRngAlgorithmDefault;
using micro::kAnetRuntimeRngAlgorithmPhilox;
using micro::kAnetRuntimeRngAlgorithmThreefry;
using micro::kAnetRuntimeRngAlgorithmUnknown;
using micro::AnetRuntimeAddParams;
using micro::AnetRuntimeArgMaxParams;
using micro::AnetRuntimeArgMinParams;
using micro::AnetRuntimeBatchMatMulParams;
using micro::AnetRuntimeBatchToSpaceNDParams;
using micro::AnetRuntimeBidirectionalSequenceLSTMParams;
using micro::AnetRuntimeBidirectionalSequenceRNNParams;
using micro::AnetRuntimeBucketizeParams;
using micro::AnetRuntimeCallOnceParams;
using micro::AnetRuntimeCastParams;
using micro::AnetRuntimeCombinerType;
using micro::AnetRuntimeConcatenationParams;
using micro::AnetRuntimeConv3DParams;
using micro::AnetRuntimeConv3DTransposeParams;
using micro::AnetRuntimeConvParams;
using micro::AnetRuntimeCumsumParams;
using micro::AnetRuntimeDepthToSpaceParams;
using micro::AnetRuntimeDepthwiseConvParams;
using micro::AnetRuntimeDivParams;
using micro::AnetRuntimeEmbeddingLookupSparseParams;
using micro::AnetRuntimeFakeQuantParams;
using micro::AnetRuntimeFullyConnectedParams;
using micro::AnetRuntimeFullyConnectedWeightsFormat;
using micro::AnetRuntimeFusedActivation;
using micro::AnetRuntimeGatherParams;
using micro::AnetRuntimeGeluParams;
using micro::AnetRuntimeHashtableParams;
using micro::AnetRuntimeIfParams;
using micro::AnetRuntimeL2NormParams;
using micro::AnetRuntimeLeakyReluParams;
using micro::AnetRuntimeLocalResponseNormParams;
using micro::AnetRuntimeLSHProjectionParams;
using micro::AnetRuntimeLSHProjectionType;
using micro::AnetRuntimeLSTMKernelType;
using micro::AnetRuntimeLSTMParams;
using micro::AnetRuntimeMatrixDiagParams;
using micro::AnetRuntimeMatrixSetDiagParams;
using micro::AnetRuntimeMirrorPaddingMode;
using micro::AnetRuntimeMirrorPaddingParams;
using micro::AnetRuntimeMulParams;
using micro::AnetRuntimeOneHotParams;
using micro::AnetRuntimePackParams;
using micro::AnetRuntimePadding;
using micro::AnetRuntimePaddingValues;
using micro::AnetRuntimePadParams;
using micro::AnetRuntimePadV2Params;
using micro::AnetRuntimePoolParams;
using micro::AnetRuntimeRandomParams;
using micro::AnetRuntimeRankParams;
using micro::AnetRuntimeReducerParams;
using micro::AnetRuntimeReduceWindowFunction;
using micro::AnetRuntimeReduceWindowFunctionAdd;
using micro::AnetRuntimeReduceWindowFunctionAll;
using micro::AnetRuntimeReduceWindowFunctionAny;
using micro::AnetRuntimeReduceWindowFunctionMax;
using micro::AnetRuntimeReduceWindowFunctionMin;
using micro::AnetRuntimeReduceWindowFunctionMul;
using micro::AnetRuntimeReduceWindowFunctionUnsupported;
using micro::AnetRuntimeReduceWindowParams;
using micro::AnetRuntimeReshapeParams;
using micro::AnetRuntimeResizeBilinearParams;
using micro::AnetRuntimeResizeNearestNeighborParams;
using micro::AnetRuntimeReverseSequenceParams;
using micro::AnetRuntimeRngAlgorithm;
using micro::AnetRuntimeRNNParams;
using micro::AnetRuntimeSequenceRNNParams;
using micro::AnetRuntimeShapeParams;
using micro::AnetRuntimeSkipGramParams;
using micro::AnetRuntimeSoftmaxParams;
using micro::AnetRuntimeSpaceToBatchNDParams;
using micro::AnetRuntimeSpaceToDepthParams;
using micro::AnetRuntimeSparseToDenseParams;
using micro::AnetRuntimeSplitParams;
using micro::AnetRuntimeSplitVParams;
using micro::AnetRuntimeSqueezeParams;
using micro::AnetRuntimeStablehloCaseParams;
using micro::AnetRuntimeStablehloCompositeParams;
using micro::AnetRuntimeStablehloConcatenateParams;
using micro::AnetRuntimeStablehloGatherParams;
using micro::AnetRuntimeStablehloPadParams;
using micro::AnetRuntimeStablehloReduceWindowParams;
using micro::AnetRuntimeStablehloRngBitGeneratorParams;
using micro::AnetRuntimeStablehloScatterParams;
using micro::AnetRuntimeStridedSliceParams;
using micro::AnetRuntimeSubParams;
using micro::AnetRuntimeSVDFParams;
using micro::AnetRuntimeTransposeConvParams;
using micro::AnetRuntimeTransposeParams;
using micro::AnetRuntimeUnidirectionalSequenceLSTMParams;
using micro::AnetRuntimeUniqueParams;
using micro::AnetRuntimeUnpackParams;
using micro::AnetRuntimeVarHandleParams;
using micro::AnetRuntimeWhileParams;

}  // namespace anet_runtime

#if !defined(ANET_MICRO_RUNTIME_NO_GLOBAL_C_ALIASES) &&                  \
    !defined(ANET_RUNTIME_CORE_C_BUILTIN_OP_DATA_H_) && \
    !defined(ANET_RUNTIME_C_BUILTIN_OP_DATA_H_) &&      \
    !defined(ANET_RUNTIME_BUILTIN_OP_DATA_H_)
using ::anet_runtime::micro::EmptyStructPlaceholder;
using ::anet_runtime::micro::kAnetRuntimeActNone;
using ::anet_runtime::micro::kAnetRuntimeActRelu;
using ::anet_runtime::micro::kAnetRuntimeActRelu6;
using ::anet_runtime::micro::kAnetRuntimeActReluN1To1;
using ::anet_runtime::micro::kAnetRuntimeActSigmoid;
using ::anet_runtime::micro::kAnetRuntimeActSignBit;
using ::anet_runtime::micro::kAnetRuntimeActTanh;
using ::anet_runtime::micro::kAnetRuntimeCombinerTypeMean;
using ::anet_runtime::micro::kAnetRuntimeCombinerTypeSqrtn;
using ::anet_runtime::micro::kAnetRuntimeCombinerTypeSum;
using ::anet_runtime::micro::kAnetRuntimeFullyConnectedWeightsFormatDefault;
using ::anet_runtime::micro::kAnetRuntimeFullyConnectedWeightsFormatShuffled4x16Int8;
using ::anet_runtime::micro::kAnetRuntimeLshProjectionDense;
using ::anet_runtime::micro::kAnetRuntimeLshProjectionSparse;
using ::anet_runtime::micro::kAnetRuntimeLshProjectionUnknown;
using ::anet_runtime::micro::kAnetRuntimeLSTMBasicKernel;
using ::anet_runtime::micro::kAnetRuntimeLSTMFullKernel;
using ::anet_runtime::micro::kAnetRuntimeMirrorPaddingReflect;
using ::anet_runtime::micro::kAnetRuntimeMirrorPaddingSymmetric;
using ::anet_runtime::micro::kAnetRuntimeMirrorPaddingUnknown;
using ::anet_runtime::micro::kAnetRuntimePaddingSame;
using ::anet_runtime::micro::kAnetRuntimePaddingUnknown;
using ::anet_runtime::micro::kAnetRuntimePaddingValid;
using ::anet_runtime::micro::kAnetRuntimeRngAlgorithmDefault;
using ::anet_runtime::micro::kAnetRuntimeRngAlgorithmPhilox;
using ::anet_runtime::micro::kAnetRuntimeRngAlgorithmThreefry;
using ::anet_runtime::micro::kAnetRuntimeRngAlgorithmUnknown;
using ::anet_runtime::micro::AnetRuntimeAddParams;
using ::anet_runtime::micro::AnetRuntimeArgMaxParams;
using ::anet_runtime::micro::AnetRuntimeArgMinParams;
using ::anet_runtime::micro::AnetRuntimeBatchMatMulParams;
using ::anet_runtime::micro::AnetRuntimeBatchToSpaceNDParams;
using ::anet_runtime::micro::AnetRuntimeBidirectionalSequenceLSTMParams;
using ::anet_runtime::micro::AnetRuntimeBidirectionalSequenceRNNParams;
using ::anet_runtime::micro::AnetRuntimeBucketizeParams;
using ::anet_runtime::micro::AnetRuntimeCallOnceParams;
using ::anet_runtime::micro::AnetRuntimeCastParams;
using ::anet_runtime::micro::AnetRuntimeCombinerType;
using ::anet_runtime::micro::AnetRuntimeConcatenationParams;
using ::anet_runtime::micro::AnetRuntimeConv3DParams;
using ::anet_runtime::micro::AnetRuntimeConv3DTransposeParams;
using ::anet_runtime::micro::AnetRuntimeConvParams;
using ::anet_runtime::micro::AnetRuntimeCumsumParams;
using ::anet_runtime::micro::AnetRuntimeDepthToSpaceParams;
using ::anet_runtime::micro::AnetRuntimeDepthwiseConvParams;
using ::anet_runtime::micro::AnetRuntimeDivParams;
using ::anet_runtime::micro::AnetRuntimeEmbeddingLookupSparseParams;
using ::anet_runtime::micro::AnetRuntimeFakeQuantParams;
using ::anet_runtime::micro::AnetRuntimeFullyConnectedParams;
using ::anet_runtime::micro::AnetRuntimeFullyConnectedWeightsFormat;
using ::anet_runtime::micro::AnetRuntimeFusedActivation;
using ::anet_runtime::micro::AnetRuntimeGatherParams;
using ::anet_runtime::micro::AnetRuntimeGeluParams;
using ::anet_runtime::micro::AnetRuntimeHashtableParams;
using ::anet_runtime::micro::AnetRuntimeIfParams;
using ::anet_runtime::micro::AnetRuntimeL2NormParams;
using ::anet_runtime::micro::AnetRuntimeLeakyReluParams;
using ::anet_runtime::micro::AnetRuntimeLocalResponseNormParams;
using ::anet_runtime::micro::AnetRuntimeLSHProjectionParams;
using ::anet_runtime::micro::AnetRuntimeLSHProjectionType;
using ::anet_runtime::micro::AnetRuntimeLSTMKernelType;
using ::anet_runtime::micro::AnetRuntimeLSTMParams;
using ::anet_runtime::micro::AnetRuntimeMatrixDiagParams;
using ::anet_runtime::micro::AnetRuntimeMatrixSetDiagParams;
using ::anet_runtime::micro::AnetRuntimeMirrorPaddingMode;
using ::anet_runtime::micro::AnetRuntimeMirrorPaddingParams;
using ::anet_runtime::micro::AnetRuntimeMulParams;
using ::anet_runtime::micro::AnetRuntimeOneHotParams;
using ::anet_runtime::micro::AnetRuntimePackParams;
using ::anet_runtime::micro::AnetRuntimePadding;
using ::anet_runtime::micro::AnetRuntimePaddingValues;
using ::anet_runtime::micro::AnetRuntimePadParams;
using ::anet_runtime::micro::AnetRuntimePadV2Params;
using ::anet_runtime::micro::AnetRuntimePoolParams;
using ::anet_runtime::micro::AnetRuntimeRandomParams;
using ::anet_runtime::micro::AnetRuntimeRankParams;
using ::anet_runtime::micro::AnetRuntimeReducerParams;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunction;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionAdd;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionAll;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionAny;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionMax;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionMin;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionMul;
using ::anet_runtime::micro::AnetRuntimeReduceWindowFunctionUnsupported;
using ::anet_runtime::micro::AnetRuntimeReduceWindowParams;
using ::anet_runtime::micro::AnetRuntimeReshapeParams;
using ::anet_runtime::micro::AnetRuntimeResizeBilinearParams;
using ::anet_runtime::micro::AnetRuntimeResizeNearestNeighborParams;
using ::anet_runtime::micro::AnetRuntimeReverseSequenceParams;
using ::anet_runtime::micro::AnetRuntimeRngAlgorithm;
using ::anet_runtime::micro::AnetRuntimeRNNParams;
using ::anet_runtime::micro::AnetRuntimeSequenceRNNParams;
using ::anet_runtime::micro::AnetRuntimeShapeParams;
using ::anet_runtime::micro::AnetRuntimeSkipGramParams;
using ::anet_runtime::micro::AnetRuntimeSoftmaxParams;
using ::anet_runtime::micro::AnetRuntimeSpaceToBatchNDParams;
using ::anet_runtime::micro::AnetRuntimeSpaceToDepthParams;
using ::anet_runtime::micro::AnetRuntimeSparseToDenseParams;
using ::anet_runtime::micro::AnetRuntimeSplitParams;
using ::anet_runtime::micro::AnetRuntimeSplitVParams;
using ::anet_runtime::micro::AnetRuntimeSqueezeParams;
using ::anet_runtime::micro::AnetRuntimeStablehloCaseParams;
using ::anet_runtime::micro::AnetRuntimeStablehloCompositeParams;
using ::anet_runtime::micro::AnetRuntimeStablehloConcatenateParams;
using ::anet_runtime::micro::AnetRuntimeStablehloGatherParams;
using ::anet_runtime::micro::AnetRuntimeStablehloPadParams;
using ::anet_runtime::micro::AnetRuntimeStablehloReduceWindowParams;
using ::anet_runtime::micro::AnetRuntimeStablehloRngBitGeneratorParams;
using ::anet_runtime::micro::AnetRuntimeStablehloScatterParams;
using ::anet_runtime::micro::AnetRuntimeStridedSliceParams;
using ::anet_runtime::micro::AnetRuntimeSubParams;
using ::anet_runtime::micro::AnetRuntimeSVDFParams;
using ::anet_runtime::micro::AnetRuntimeTransposeConvParams;
using ::anet_runtime::micro::AnetRuntimeTransposeParams;
using ::anet_runtime::micro::AnetRuntimeUnidirectionalSequenceLSTMParams;
using ::anet_runtime::micro::AnetRuntimeUniqueParams;
using ::anet_runtime::micro::AnetRuntimeUnpackParams;
using ::anet_runtime::micro::AnetRuntimeVarHandleParams;
using ::anet_runtime::micro::AnetRuntimeWhileParams;
#endif
#endif  // __cplusplus

#endif  // ANET_RUNTIME_MICRO_BUILTIN_OP_DATA_H_
