PRINTF_PATH := $(DOWNLOADS_DIR)/eyalroz_printf
THIRD_PARTY_CC_SRCS += \
  $(PRINTF_PATH)/src/printf/printf.c
THIRD_PARTY_CC_HDRS += \
  $(PRINTF_PATH)/src/printf/printf.h

INCLUDES += \
	-I$(PRINTF_PATH)/src
