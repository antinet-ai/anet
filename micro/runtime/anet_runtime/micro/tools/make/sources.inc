# Source definitions for ANET_MICRO_RUNTIME

MICROLITE_CC_BASE_SRCS := \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/*.cc) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/*.cc) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_planner/*.cc) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/internal/*.cc) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/internal/reference/*.cc)

MICROLITE_CC_HDRS := \
  $(wildcard $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)signal/src/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/benchmarks/*model_data.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/c/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/internal/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/internal/reference/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/internal/reference/integer_ops/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/*.h) \
  $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_planner/*.h) \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/schema/schema_generated.h \
  $(ANET_FRAMEWORK_ROOT)LICENSE

# some kiss fft source file has to be included in header sections because
# the implemenation of three different resolution fft from one single c file.
# See http://b/201319430 for additional context.
THIRD_PARTY_CC_HDRS := \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/allocator.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/array.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/base.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/buffer.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/buffer_ref.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/code_generator.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/code_generators.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/default_allocator.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/detached_buffer.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/file_manager.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/flatbuffer_builder.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/flatbuffers.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/flex_flat_util.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/flexbuffers.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/grpc.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/hash.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/idl.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/minireflect.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/reflection.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/reflection_generated.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/registry.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/stl_emulation.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/string.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/struct.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/table.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/util.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/vector.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/vector_downward.h \
$(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/verifier.h \
$(DOWNLOADS_DIR)/flatbuffers/LICENSE \
$(DOWNLOADS_DIR)/kissfft/COPYING \
$(DOWNLOADS_DIR)/kissfft/LICENSES/BSD-3-Clause \
$(DOWNLOADS_DIR)/kissfft/kiss_fft.c \
$(DOWNLOADS_DIR)/kissfft/kiss_fft.h \
$(DOWNLOADS_DIR)/kissfft/_kiss_fft_guts.h \
$(DOWNLOADS_DIR)/kissfft/kiss_fft_log.h \
$(DOWNLOADS_DIR)/kissfft/kiss_fftr.c \
$(DOWNLOADS_DIR)/kissfft/kiss_fftr.h

# These two must be defined before we include the target specific Makefile.inc
# because we filter out the examples that are not supported for those targets.
# See targets/xtensa_xpg_makefile.inc for an example.
#
# We limit max depth of directories to search to not include target specific
# Makefiles that are included directly by the main example Makefile. See
# examples/micro_speech/Makefile.inc for an example. At the same time, we
# search till an arbitrary depth for files named Makefile_internal.inc as a way
# to bypass this check and allow for deeper directory structures.
MICRO_LITE_EXAMPLE_TESTS := $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/examples/*/Makefile.inc)

# Internal examples are copied outside the ANET_MICRO_RUNTIME repo in google.
ifneq ($(EXTERNAL_DIR),)
  MICRO_LITE_EXAMPLE_TESTS += $(call recursive_find,$(EXTERNAL_DIR)/,Makefile_internal.inc)
endif

# Kernel integration tests must be excluded on certain targets.
MICRO_LITE_INTEGRATION_TESTS += $(call recursive_find,$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/,Makefile.inc)

OLD_MICRO_LITE_BENCHMARKS := $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/benchmarks/Makefile.inc)
MICRO_LITE_BENCHMARKS := $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/tools/benchmarking/Makefile.inc)

MICRO_LITE_LAYER_BY_LAYER_OUTPUT := $(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/tools/Makefile.inc)

MICROLITE_BENCHMARK_SRCS := \
$(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/benchmarks/*benchmark.cc) \
$(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/tools/benchmarking/*benchmark.cc)

MICROLITE_TEST_SRCS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/fake_micro_context_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/flatbuffer_utils_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/hexdump_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_arena_threshold_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_helpers_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_allocation_info_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_interpreter_context_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_interpreter_graph_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_interpreter_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_log_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_mutable_op_resolver_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_resource_variable_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_time_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/micro_utils_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/recording_micro_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/span_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/static_vector_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/non_persistent_arena_buffer_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/persistent_arena_buffer_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/recording_single_arena_buffer_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/arena_allocator/single_arena_buffer_allocator_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/testing_helpers_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_planner/greedy_memory_planner_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_planner/linear_memory_planner_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_planner/non_persistent_buffer_planner_shim_test.cc

MICROLITE_CC_KERNEL_SRCS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/activations.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/activations_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/add.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/add_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/add_n.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/arg_min_max.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/assign_variable.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/basic_classifier.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/batch_matmul.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/batch_matmul_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/batch_to_space_nd.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/broadcast_args.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/broadcast_to.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/call_once.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/cast.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/ceil.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/circular_buffer.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/circular_buffer_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/comparisons.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/comparisons_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/concatenation.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/cumsum.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_huffman.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_lut.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_prune.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decompress.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decompress_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/depth_to_space.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/depthwise_conv.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/depthwise_conv_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/dequantize.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/dequantize_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/detection_postprocess.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/div.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/dynamic_update_slice.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/elementwise.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/elu.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/embedding_lookup.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/ethosu.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/exp.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/expand_dims.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/fill.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor_div.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor_mod.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/fully_connected.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/fully_connected_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/gather.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/gather_nd.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/hard_swish.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/hard_swish_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/if.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/kernel_runner.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/kernel_util.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/l2norm.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/l2_pool_2d.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/leaky_relu.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/leaky_relu_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logical.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logical_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logistic.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logistic_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/log_softmax.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/lstm_eval.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/lstm_eval_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/maximum_minimum.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/mirror_pad.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/mul.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/mul_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/neg.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pack.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pad.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pad_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pooling.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pooling_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/prelu.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/prelu_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/quantize.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/quantize_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/read_variable.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reduce.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reduce_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reshape.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reshape_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/resize_bilinear.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/resize_nearest_neighbor.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reverse.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/round.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/select.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/shape.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/slice.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/softmax.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/softmax_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/space_to_batch_nd.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/space_to_depth.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/split.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/split_v.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/squared_difference.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/squared_difference_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/squeeze.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/strided_slice.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/strided_slice_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/sub.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/sub_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/svdf.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/svdf_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/tanh.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/tanh_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/transpose.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/transpose_common.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/transpose_conv.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/unidirectional_sequence_lstm.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/unpack.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/var_handle.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/while.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/zeros_like.cc

MICROLITE_CC_SIGNAL_KERNEL_SRCS := \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/delay.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/energy.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/fft_auto_scale_kernel.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/fft_auto_scale_common.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_log.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_square_root.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_square_root_common.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_spectral_subtraction.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/framer.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/irfft.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/rfft.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/stacker.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/overlap_add.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/pcan.cc \
$(ANET_FRAMEWORK_ROOT)signal/micro/kernels/window.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/circular_buffer.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/energy.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/fft_auto_scale.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/filter_bank.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/filter_bank_log.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/filter_bank_square_root.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/filter_bank_spectral_subtraction.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/irfft_float.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/irfft_int16.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/irfft_int32.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/log.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/max_abs.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/msb_32.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/msb_64.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/overlap_add.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/pcan_argc_fixed.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/rfft_float.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/rfft_int16.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/rfft_int32.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/square_root_32.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/square_root_64.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/window.cc

MICROLITE_TEST_HDRS := \
$(wildcard $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/testing/*.h)