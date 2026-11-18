ifeq ($(OPTIMIZED_KERNEL_DIR), xtensa)
   EXAMPLE_NAME:=pytorch_to_anet_runtime
   PYTORCH_TO_ANET_RUNTIME_TEST_SRCS := \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/$(EXAMPLE_NAME)/$(EXAMPLE_NAME)_test.cc \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/$(EXAMPLE_NAME)/pytorch_images_dog_jpg.cc \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/pytorch_to_anet_runtime/pytorch_op_resolver.cc \

   PYTORCH_TO_ANET_RUNTIME_GENERATOR_INPUTS := \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/pytorch_to_anet_runtime/mobilenet_v2_quantized_1x3x224x224.tflite

   PYTORCH_TO_ANET_RUNTIME_HDRS := \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/$(EXAMPLE_NAME)/pytorch_images_dog_jpg.h \
    $(ANET_FRAMEWORK_ROOT)third_party/xtensa/examples/pytorch_to_anet_runtime/pytorch_op_resolver.h \


   ## Tests loading and running a mobilenet v2 model.
   ifneq ($(TARGET_ARCH), hifi5)
     $(eval $(call microlite_test,pytorch_to_anet_runtime_test,\
     $(PYTORCH_TO_ANET_RUNTIME_TEST_SRCS),$(PYTORCH_TO_ANET_RUNTIME_HDRS),$(PYTORCH_TO_ANET_RUNTIME_GENERATOR_INPUTS)))
   endif
endif

