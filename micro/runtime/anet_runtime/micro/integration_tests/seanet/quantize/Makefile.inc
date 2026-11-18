integration_tests_seanet_quantize_GENERATOR_INPUTS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize0.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize1.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize0_input0_int32.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize0_golden_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize1_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/quantize1_golden_int32.csv

integration_tests_seanet_quantize_SRCS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/quantize/integration_tests.cc \
$(ANET_FRAMEWORK_ROOT)python/anet_runtime_micro/python_ops_resolver.cc \

integration_tests_seanet_quantize_HDR := \
$(ANET_FRAMEWORK_ROOT)python/anet_runtime_micro/python_ops_resolver.h \

$(eval $(call microlite_test,integration_tests_seanet_quantize_test,\
$(integration_tests_seanet_quantize_SRCS),$(integration_tests_seanet_quantize_HDR),$(integration_tests_seanet_quantize_GENERATOR_INPUTS)))
