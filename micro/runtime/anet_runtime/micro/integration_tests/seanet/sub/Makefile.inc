integration_tests_seanet_sub_GENERATOR_INPUTS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub0.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub1.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub2.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub3.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub4.tflite \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub0_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub0_input1_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub0_golden_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub1_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub1_input1_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub1_golden_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub2_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub2_input1_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub2_golden_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub3_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub3_input1_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub3_golden_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub4_input0_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub4_input1_int16.csv \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/sub4_golden_int16.csv \

integration_tests_seanet_sub_SRCS := \
$(ANET_FRAMEWORK_ROOT)anet_runtime/micro/integration_tests/seanet/sub/integration_tests.cc  \
$(ANET_FRAMEWORK_ROOT)python/anet_runtime_micro/python_ops_resolver.cc \


integration_tests_seanet_sub_HDR := \
$(ANET_FRAMEWORK_ROOT)python/anet_runtime_micro/python_ops_resolver.h \


$(eval $(call microlite_test,integration_tests_seanet_sub_test,\
$(integration_tests_seanet_sub_SRCS),$(integration_tests_seanet_sub_HDR),$(integration_tests_seanet_sub_GENERATOR_INPUTS)))