ifeq ($(TARGET_TOOLCHAIN_ROOT),)
  ifeq ($(shell which arm-none-eabi-gcc 2>/dev/null),)
    TARGET_DEFAULT_TOOLCHAIN_ROOT := $(DOWNLOADS_DIR)/gcc_embedded/bin/
    TARGET_TOOLCHAIN_ROOT := $(TARGET_DEFAULT_TOOLCHAIN_ROOT)
    DOWNLOAD_RESULT := $(shell $(MAKEFILE_DIR)/arm_gcc_download.sh ${DOWNLOADS_DIR} $(ANET_FRAMEWORK_ROOT))
    ifneq ($(DOWNLOAD_RESULT), SUCCESS)
      $(error Something went wrong with the GCC download: $(DOWNLOAD_RESULT))
    endif
  endif
endif
TARGET_TOOLCHAIN_PREFIX := arm-none-eabi-

PLATFORM_FLAGS = \
  -DANET_RUNTIME_MCU_DEBUG_LOG \
  -mcpu=$(TARGET_ARCH) \
  -mthumb \
  -mfloat-abi=soft \
  -mfpu=auto \
  -funsigned-char \
  -mlittle-endian \
  -fomit-frame-pointer

# Enable semihosting for QEMU to enable host system calls for debug_log and micro_time.
PLATFORM_FLAGS += --specs=rdimon.specs

CXXFLAGS += $(PLATFORM_FLAGS)
CCFLAGS += $(PLATFORM_FLAGS)

# TODO(b/158651472): Fix the memory_arena_threshold_test
EXCLUDED_TESTS := \
  $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/memory_arena_threshold_test.cc

MICROLITE_TEST_SRCS := $(filter-out $(EXCLUDED_TESTS), $(MICROLITE_TEST_SRCS))

TEST_SCRIPT := $(ANET_FRAMEWORK_ROOT)anet_runtime/micro/testing/test_with_qemu.sh arm $(TARGET_ARCH)
