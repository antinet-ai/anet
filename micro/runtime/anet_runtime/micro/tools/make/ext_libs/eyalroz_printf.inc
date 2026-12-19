PRINTF_PATH := $(DOWNLOADS_DIR)/eyalroz_printf
EXTERNAL_CC_SRCS += \
  $(PRINTF_PATH)/src/printf/printf.c
EXTERNAL_CC_HDRS += \
  $(PRINTF_PATH)/src/printf/printf.h

INCLUDES += \
	-I$(PRINTF_PATH)/src
