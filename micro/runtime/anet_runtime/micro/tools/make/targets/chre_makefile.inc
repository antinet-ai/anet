# Remove flexbuffers library and detection postprocess kernel from chre build
# due to string dependencies.
EXCLUDED_CC_SRCS := \
  anet_runtime/micro/kernels/circular_buffer.cc \
  anet_runtime/micro/kernels/detection_postprocess.cc \
  anet_runtime/micro/kernels/flexbuffers_generated_data.cc

EXCLUDED_TESTS := \
  anet_runtime/micro/kernels/detection_postprocess_test.cc

EXCLUDED_HDRS := \
  $(DOWNLOADS_DIR)/flatbuffers/include/flatbuffers/flexbuffers.h

EXCLUDED_KERNEL_HDRS := \
  anet_runtime/micro/kernels/flexbuffers_generated_data.h

MICROLITE_CC_KERNEL_SRCS := $(filter-out $(EXCLUDED_CC_SRCS),$(MICROLITE_CC_KERNEL_SRCS))
MICROLITE_TEST_SRCS := $(filter-out $(EXCLUDED_TESTS),$(MICROLITE_TEST_SRCS))
THIRD_PARTY_CC_HDRS := $(filter-out $(EXCLUDED_HDRS),$(THIRD_PARTY_CC_HDRS))
MICROLITE_CC_HDRS := $(filter-out $(EXCLUDED_KERNEL_HDRS),$(MICROLITE_CC_HDRS))

include $(MAKEFILE_DIR)/ext_libs/eyalroz_printf.inc
