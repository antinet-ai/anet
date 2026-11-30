#include "chat_screen.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "esp_lcd_io_i2c.h"
#include "esp_lcd_panel_ops.h"
#include "esp_lcd_panel_ssd1306.h"
#include "esp_timer.h"
#include "screen_font.h"

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define SCREEN_COLUMNS (SCREEN_WIDTH / ANET_SCREEN_FONT_WIDTH)
#define SCREEN_ROWS (SCREEN_HEIGHT / 8)
#define REPLY_ROWS (SCREEN_ROWS - 2)
#define REDRAW_INTERVAL_US 500000
#define I2C_SPEED_HZ 400000
/* A screen that takes longer than this to take a frame is treated as gone (SCR-4). */
#define I2C_TIMEOUT_MS 100
#define PROBE_TIMEOUT_MS 50

typedef struct {
  uint8_t state;
  esp_lcd_panel_handle_t panel;
  char header[SCREEN_COLUMNS + 1];
  char reply[REPLY_ROWS][SCREEN_COLUMNS + 1];
  int reply_row;
  /* The reply's row is full and the next character starts a new one. */
  bool row_full;
  bool has_speed;
  uint32_t tokens_per_second_times_1000;
  uint32_t context_used;
  uint32_t context_size;
  bool changed;
  int64_t drawn_at;
  /* The frame as the SSD1306 takes it: eight 128-byte pages, bit 0 the top pixel of a column. */
  uint8_t frame[SCREEN_WIDTH * SCREEN_HEIGHT / 8];
} Screen;

static Screen screen = {.state = ANET_CHAT_LINK_SCREEN_ABSENT};

static bool Working(void) { return screen.state == ANET_CHAT_LINK_SCREEN_WORKING; }

static void SetHeader(const char* state) {
  snprintf(screen.header, sizeof(screen.header), "%s", state);
  screen.changed = true;
}

static void ClearReply(void) {
  memset(screen.reply, 0, sizeof(screen.reply));
  screen.reply_row = 0;
  screen.row_full = false;
  screen.changed = true;
}

static void NewRow(void) {
  if (screen.reply_row + 1 < REPLY_ROWS) {
    ++screen.reply_row;
  } else {
    memmove(screen.reply[0], screen.reply[1], sizeof(screen.reply[0]) * (REPLY_ROWS - 1));
    memset(screen.reply[REPLY_ROWS - 1], 0, sizeof(screen.reply[0]));
  }
  screen.row_full = false;
}

/* Adds one character to the reply, wrapping at a space where the row holds one, so a word moves
 * whole to the next row unless it fills a row by itself. */
static void AddCharacter(char character) {
  if (character == '\n') {
    NewRow();
    return;
  }
  char* row = screen.reply[screen.reply_row];
  size_t length = strlen(row);
  if (screen.row_full || length == SCREEN_COLUMNS) {
    if (character == ' ') {
      screen.row_full = true;
      return;
    }
    char* space = strrchr(row, ' ');
    char carried[SCREEN_COLUMNS + 1] = {0};
    if (space != NULL && !screen.row_full) {
      snprintf(carried, sizeof(carried), "%s", space + 1);
      *space = '\0';
    }
    NewRow();
    row = screen.reply[screen.reply_row];
    snprintf(row, SCREEN_COLUMNS + 1, "%s", carried);
    length = strlen(row);
  }
  if (length == 0 && character == ' ') {
    return;
  }
  row[length] = character;
  row[length + 1] = '\0';
}

/* The font holds printable ASCII; any other character shows as one '?'. */
static void AddText(const uint8_t* text, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    const uint8_t byte = text[index];
    if (byte == '\n' || (byte >= ANET_SCREEN_FONT_FIRST && byte < 0x7F)) {
      AddCharacter((char)byte);
    } else if (byte >= 0xC0 || byte == '\t') {
      AddCharacter(byte == '\t' ? ' ' : '?');
    }
  }
  screen.changed = true;
}

static void AddWords(const char* words) { AddText((const uint8_t*)words, strlen(words)); }

static void SetContext(uint32_t used, uint32_t size) {
  screen.context_used = used;
  screen.context_size = size;
  screen.changed = true;
}

static void PutRow(int row, const char* text) {
  uint8_t* page = &screen.frame[row * SCREEN_WIDTH];
  for (int column = 0; column < SCREEN_COLUMNS && text[column] != '\0'; ++column) {
    const unsigned char character = (unsigned char)text[column];
    if (character < ANET_SCREEN_FONT_FIRST ||
        character >= ANET_SCREEN_FONT_FIRST + ANET_SCREEN_FONT_GLYPHS) {
      continue;
    }
    const uint8_t* glyph = anet_screen_font[character - ANET_SCREEN_FONT_FIRST];
    memcpy(&page[column * ANET_SCREEN_FONT_WIDTH], glyph, ANET_SCREEN_FONT_WIDTH);
  }
}

static void Draw(void) {
  memset(screen.frame, 0, sizeof(screen.frame));
  PutRow(0, screen.header);
  for (int row = 0; row < REPLY_ROWS; ++row) {
    PutRow(1 + row, screen.reply[row]);
  }
  char context[SCREEN_COLUMNS + 1] = "";
  if (screen.context_size > 0) {
    snprintf(context, sizeof(context), "%u/%u", (unsigned)screen.context_used,
             (unsigned)screen.context_size);
  }
  char speed[SCREEN_COLUMNS + 1] = "";
  if (screen.has_speed) {
    const uint32_t hundredths = (screen.tokens_per_second_times_1000 + 5) / 10;
    snprintf(speed, sizeof(speed), "%u.%02u tok/s", (unsigned)(hundredths / 100),
             (unsigned)(hundredths % 100));
  }
  // The speed on the left and the context on the right; both fit a row together.
  char footer[SCREEN_COLUMNS + 1];
  memset(footer, ' ', SCREEN_COLUMNS);
  footer[SCREEN_COLUMNS] = '\0';
  const size_t context_length = strlen(context);
  memcpy(footer, speed, strlen(speed));
  memcpy(&footer[SCREEN_COLUMNS - context_length], context, context_length);
  PutRow(SCREEN_ROWS - 1, footer);
  screen.drawn_at = esp_timer_get_time();
  screen.changed = false;
  if (esp_lcd_panel_draw_bitmap(screen.panel, 0, 0, SCREEN_WIDTH, SCREEN_HEIGHT, screen.frame) !=
      ESP_OK) {
    screen.state = ANET_CHAT_LINK_SCREEN_FAILED;
  }
}

void anet_chat_screen_start(void) {
  const i2c_master_bus_config_t bus_config = {
      .i2c_port = -1,
      .sda_io_num = ANET_CHAT_DISPLAY_SDA,
      .scl_io_num = ANET_CHAT_DISPLAY_SCL,
      .clk_source = I2C_CLK_SRC_DEFAULT,
      .glitch_ignore_cnt = 7,
      .flags.enable_internal_pullup = true,
  };
  i2c_master_bus_handle_t bus = NULL;
  if (i2c_new_master_bus(&bus_config, &bus) != ESP_OK) {
    screen.state = ANET_CHAT_LINK_SCREEN_FAILED;
    return;
  }
  if (i2c_master_probe(bus, ANET_CHAT_DISPLAY_ADDRESS, PROBE_TIMEOUT_MS) != ESP_OK) {
    screen.state = ANET_CHAT_LINK_SCREEN_ABSENT;
    return;
  }
  const esp_lcd_panel_io_i2c_config_t io_config = {
      .dev_addr = ANET_CHAT_DISPLAY_ADDRESS,
      .scl_speed_hz = I2C_SPEED_HZ,
      .transaction_timeout_ms = I2C_TIMEOUT_MS,
      .control_phase_bytes = 1,
      .dc_bit_offset = 6,
      .lcd_cmd_bits = 8,
      .lcd_param_bits = 8,
  };
  esp_lcd_panel_io_handle_t io = NULL;
  esp_lcd_panel_ssd1306_config_t ssd1306_config = {.height = SCREEN_HEIGHT};
  const esp_lcd_panel_dev_config_t panel_config = {
      .bits_per_pixel = 1, .reset_gpio_num = -1, .vendor_config = &ssd1306_config};
  // ESP-IDF's driver scans the panel unmirrored, which shows these modules upside down; both
  // mirrors give the common upright orientation with the pins along the top edge.
  if (esp_lcd_new_panel_io_i2c(bus, &io_config, &io) != ESP_OK ||
      esp_lcd_new_panel_ssd1306(io, &panel_config, &screen.panel) != ESP_OK ||
      esp_lcd_panel_reset(screen.panel) != ESP_OK || esp_lcd_panel_init(screen.panel) != ESP_OK ||
      esp_lcd_panel_mirror(screen.panel, true, true) != ESP_OK ||
      esp_lcd_panel_disp_on_off(screen.panel, true) != ESP_OK) {
    screen.state = ANET_CHAT_LINK_SCREEN_FAILED;
    return;
  }
  screen.state = ANET_CHAT_LINK_SCREEN_WORKING;
  SetHeader("starting");
  AddWords("checking the model");
  Draw();
}

void anet_chat_screen_observe(void* context, const anet_chat_link_event* event) {
  (void)context;
  if (!Working()) {
    return;
  }
  switch (event->kind) {
    case ANET_CHAT_LINK_EVENT_MODEL:
      ClearReply();
      screen.has_speed = false;
      if (event->model_state == ANET_CHAT_LINK_MODEL_SERVED) {
        SetHeader("ready");
        SetContext(event->context_used, event->context_size);
      } else {
        SetHeader("no model");
        AddWords(event->reason);
        SetContext(0, 0);
      }
      break;
    case ANET_CHAT_LINK_EVENT_READING:
      SetHeader("reading");
      ClearReply();
      break;
    case ANET_CHAT_LINK_EVENT_TEXT:
      if (strcmp(screen.header, "writing") != 0) {
        SetHeader("writing");
      }
      AddText(event->text, event->text_size);
      break;
    case ANET_CHAT_LINK_EVENT_REPLY_END:
      SetHeader("ready");
      screen.has_speed = true;
      screen.tokens_per_second_times_1000 = event->tokens_per_second_times_1000;
      SetContext(event->context_used, event->context_size);
      break;
    case ANET_CHAT_LINK_EVENT_RESET:
      SetHeader("ready");
      ClearReply();
      screen.has_speed = false;
      SetContext(event->context_used, event->context_size);
      break;
  }
}

void anet_chat_screen_draw_if_due(void) {
  if (Working() && screen.changed &&
      esp_timer_get_time() - screen.drawn_at >= REDRAW_INTERVAL_US) {
    Draw();
  }
}

TickType_t anet_chat_screen_wait_ticks(void) {
  if (!Working() || !screen.changed) {
    return portMAX_DELAY;
  }
  const int64_t remaining_us = REDRAW_INTERVAL_US - (esp_timer_get_time() - screen.drawn_at);
  if (remaining_us <= 0) {
    return 0;
  }
  return pdMS_TO_TICKS(remaining_us / 1000) + 1;
}

uint8_t anet_chat_screen_state(void* context) {
  (void)context;
  return screen.state;
}
