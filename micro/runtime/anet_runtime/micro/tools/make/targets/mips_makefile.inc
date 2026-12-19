TARGET_ARCH := mips
TARGET_TOOLCHAIN_PREFIX := mips-elf-


# Allow additional flags on the command line for debugging.
MIPS_EXTRA_CFLAGS :=

export PATH := $(TARGET_TOOLCHAIN_ROOT):$(PATH)

PLATFORM_FLAGS = \
  -fno-builtin-printf \
  -DANET_RUNTIME_MCU_DEBUG_LOG \
  -DANET_RUNTIME_USE_GLOBAL_CMATH_FUNCTIONS \
  -fno-delete-null-pointer-checks \
  -fomit-frame-pointer

CXXFLAGS += $(PLATFORM_FLAGS) \
  -fpermissive \
  -fno-use-cxa-atexit \
  -DANET_RUNTIME_USE_GLOBAL_MIN \
  -DANET_RUNTIME_USE_GLOBAL_MAX

CCFLAGS += $(PLATFORM_FLAGS)

CCFLAGS += $(MIPS_EXTRA_CFLAGS)
CXXFLAGS += $(MIPS_EXTRA_CFLAGS)
