# TODO(b/288938993): de-dupe internal wrapper directory and remove this
MICROLITE_CC_KERNEL_SRCS += \
$(ANET_FRAMEWORK_ROOT)signal/src/kiss_fft_wrappers/kiss_fft_float.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/kiss_fft_wrappers/kiss_fft_int16.cc \
$(ANET_FRAMEWORK_ROOT)signal/src/kiss_fft_wrappers/kiss_fft_int32.cc

MICROLITE_CC_HDRS += \
$(wildcard $(ANET_FRAMEWORK_ROOT)signal/src/kiss_fft_wrappers/*.h) \
