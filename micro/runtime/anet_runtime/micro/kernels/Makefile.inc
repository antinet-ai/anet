# This file includes kernel test targets only.

# These tests needs additional dependencies beyond libanet_framework-microlite.a.
$(eval $(call microlite_test,kernel_detection_postprocess_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/detection_postprocess_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/detection_postprocess_flexbuffers_generated_data.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/detection_postprocess_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_circular_buffer_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/circular_buffer_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/circular_buffer_flexbuffers_generated_data.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/circular_buffer_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_conv_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_test_common.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/conv_test_data.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_test.h \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/conv_test_data.h))

$(eval $(call microlite_test,kernel_transpose_conv_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/transpose_conv_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_test_common.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/conv_test.h))

$(eval $(call microlite_test,kernel_lstm_eval_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/lstm_eval_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/lstm_test_data.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/lstm_test_data.h))

$(eval $(call microlite_test,unidirectional_sequence_lstm_test,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/unidirectional_sequence_lstm_test.cc \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/lstm_test_data.cc,\
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/testdata/lstm_test_data.h))

$(eval $(call microlite_test,kernel_signal_delay_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/delay_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/delay_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/delay_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_energy_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/energy_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/energy_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/energy_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_fft_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/fft_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/fft_flexbuffers_generated_data.cc \
  $(ANET_FRAMEWORK_ROOT)signal/testdata/fft_test_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/fft_flexbuffers_generated_data.h))

$(eval $(call microlite_test,signal_kiss_fft_wrappers_test,\
  $(ANET_FRAMEWORK_ROOT)signal/src/kiss_fft_wrappers/kiss_fft_wrappers_test.cc))

$(eval $(call microlite_test,kernel_signal_framer_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/framer_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/framer_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/framer_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_filter_bank_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_filter_bank_log_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_log_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_log_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_log_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_filter_bank_square_root_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_square_root_test.cc))  

$(eval $(call microlite_test,kernel_signal_filter_bank_spectral_subtraction_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_spectral_subtraction_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_spectral_subtraction_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/filter_bank_spectral_subtraction_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_overlap_add_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/overlap_add_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/overlap_add_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/overlap_add_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_pcan_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/pcan_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/pcan_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/pcan_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_stacker_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/stacker_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/stacker_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/stacker_flexbuffers_generated_data.h))

$(eval $(call microlite_test,kernel_signal_window_test,\
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/window_test.cc \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/window_flexbuffers_generated_data.cc, \
  $(ANET_FRAMEWORK_ROOT)signal/micro/kernels/window_flexbuffers_generated_data.h))

# For kernel tests without extra dependencies (beyond libanet_framework-microlite.a),
# use simple for loop to generate their make targets in a common way.
MICROLITE_KERNEL_SIMPLE_TEST_SRCS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/activations_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/add_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/add_n_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/arg_min_max_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/basic_classifier_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/batch_matmul_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/batch_to_space_nd_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/broadcast_args_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/broadcast_to_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/cast_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/ceil_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/comparisons_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/concatenation_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/cumsum_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_huffman_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_lut_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_state_prune_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decode_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/depth_to_space_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/depthwise_conv_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/dequantize_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/div_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/dynamic_update_slice_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/elementwise_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/elu_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/embedding_lookup_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/exp_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/expand_dims_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/fill_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor_div_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/floor_mod_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/fully_connected_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/gather_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/gather_nd_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/hard_swish_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/l2norm_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/l2_pool_2d_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/leaky_relu_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logical_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/logistic_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/log_softmax_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/maximum_minimum_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/mirror_pad_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/mul_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/neg_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pack_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pad_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/pooling_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/prelu_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/quantization_util_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/quantize_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reduce_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reshape_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/resize_bilinear_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/resize_nearest_neighbor_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/reverse_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/round_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/select_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/shape_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/slice_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/softmax_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/space_to_batch_nd_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/space_to_depth_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/split_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/split_v_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/squared_difference_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/squeeze_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/strided_slice_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/sub_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/svdf_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/tanh_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/transpose_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/unpack_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/while_test.cc \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/zeros_like_test.cc

ifeq ($(ENABLE_COMPRESSION), yes)
MICROLITE_KERNEL_SIMPLE_TEST_SRCS += $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/kernels/decompress_test.cc
endif

# Generate simple kernel test targets in a common way
$(foreach TEST_TARGET,$(MICROLITE_KERNEL_SIMPLE_TEST_SRCS),\
$(eval $(call microlite_test,kernel_$(notdir $(basename $(TEST_TARGET))),$(TEST_TARGET))))
