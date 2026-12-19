BUILD_TYPE :=
DISABLE_EXCEPTIONS := true

COMMON_FLAGS := \
  -fno-unwind-tables \
  -ffunction-sections \
  -fdata-sections \
  -fmessage-length=0 \
  -DANET_MICRO_RUNTIME_REMOVE_VIRTUAL_DELETE \
  -DFLATBUFFERS_LOCALE_INDEPENDENT=0 \
  -DFLATBUFFERS_PREFER_PRINTF=1

CXX := clang++
CC := clang
AR := ar

INCLUDES := \
  -I. \
  -I./externals/flatbuffers/include \
  -I./externals/kissfft

ifneq ($(ANET_FRAMEWORK_ROOT),)
  INCLUDES += -I$(ANET_FRAMEWORK_ROOT)
endif

ifneq ($(EXTERNAL_DIR),)
  INCLUDES += -I$(EXTERNAL_DIR)
endif

ifeq ($(BUILD_TYPE), cmsis_nn)
  CXX := arm-none-eabi-g++
  CC := arm-none-eabi-gcc
  AR := arm-none-eabi-ar

  INCLUDES += \
    -I./externals/cmsis \
    -I./externals/cmsis_nn \
    -I./externals/cmsis_nn/Include \
    -I./externals/cmsis/CMSIS/Core/Include

  COMMON_FLAGS += \
    -DANET_RUNTIME_MCU_DEBUG_LOG \
    -DPROJECT_GENERATION \
    -mthumb \
    -mlittle-endian \
    -funsigned-char \
    -fomit-frame-pointer \
    -MD \
    -DCMSIS_NN

endif

CXXFLAGS := \
  -std=c++17 \
  -fno-rtti \
  -fno-threadsafe-statics \
  $(COMMON_FLAGS)

ifeq ($(DISABLE_EXCEPTIONS), true)
  CXXFLAGS += -fno-exceptions
endif

CCFLAGS := \
  -std=c17 \
  $(COMMON_FLAGS)

ARFLAGS := -r

GENDIR := gen
OBJDIR := $(GENDIR)/obj
BINDIR := $(GENDIR)/bin
LIB := $(GENDIR)/libanet_micro_runtime.a

ANET_MICRO_RUNTIME_CC_SRCS := $(shell find $(ANET_FRAMEWORK_ROOT)anet_framework -name "*.cc" -o -name "*.c")
ANET_MICRO_RUNTIME_CC_SRCS += $(shell find $(ANET_FRAMEWORK_ROOT)signal -name "*.cc" -o -name "*.c")
OBJS := $(addprefix $(OBJDIR)/, $(patsubst %.c,%.o,$(patsubst %.cc,%.o,$(ANET_MICRO_RUNTIME_CC_SRCS))))

# if the external printf library is present, add the include paths
ANET_MICRO_RUNTIME_PRINTF_PATH := $(shell find externals -name eyalroz_printf)
ifneq ($(ANET_MICRO_RUNTIME_PRINTF_PATH),)
  INCLUDES += \
    -I./externals
endif

$(OBJDIR)/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CCFLAGS) $(INCLUDES) -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	$(AR) $(ARFLAGS) $(LIB) $(OBJS)

clean:
	rm -rf $(GENDIR)

libanet_micro_runtime: $(LIB)

HELLO_WORLD_SRCS := $(wildcard examples/hello_world/*.cc)
HELLO_WORLD_SRCS += $(wildcard examples/hello_world/models/*.cc)
HELLO_WORLD_INCLUDES := $(INCLUDES) -I./examples/hello_world

hello_world: libanet_micro_runtime
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) $(HELLO_WORLD_SRCS) $(HELLO_WORLD_INCLUDES) $(LIB) -o $(BINDIR)/$@

MICRO_SPEECH_SRCS := $(wildcard examples/micro_speech/*.cc)
MICRO_SPEECH_SRCS += $(wildcard examples/micro_speech/*/*.cc)
MICRO_SPEECH_EXTERNAL_SRCS :=
MICRO_SPEECH_INCLUDES := $(INCLUDES) -I./examples/micro_speech

micro_speech: libanet_micro_runtime
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) $(MICRO_SPEECH_SRCS) $(MICRO_SPEECH_EXTERNAL_SRCS) $(MICRO_SPEECH_INCLUDES) $(LIB) -o $(BINDIR)/$@

PERSON_DETECTION_SRCS := $(wildcard examples/person_detection/*.cc)
PERSON_DETECTION_EXTERNAL_SRCS := $(wildcard externals/person_model_int8/*.cc)
PERSON_DETECTION_INCLUDES := $(INCLUDES) -I./examples/person_detection

person_detection: libanet_micro_runtime
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) $(PERSON_DETECTION_SRCS) $(PERSON_DETECTION_EXTERNAL_SRCS) $(PERSON_DETECTION_INCLUDES) $(LIB) -o $(BINDIR)/$@

examples: hello_world micro_speech person_detection
