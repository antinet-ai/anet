#include <string.h>

#include "chat_link.h"
#include "driver/i2c_master.h"
#include "esp_lcd_io_i2c.h"
#include "esp_lcd_panel_ops.h"
#include "esp_lcd_panel_ssd1306.h"
#include "screen_font.h"
#include "screen_panel.h"

#define SCREEN_HEIGHT (ANET_SCREEN_PANEL_LINES * 8)
#define I2C_SPEED_HZ 400000
/* A screen that takes longer than this to take a line is treated as gone (SCR-4). */
#define I2C_TIMEOUT_MS 100
#define PROBE_TIMEOUT_MS 50

static esp_lcd_panel_handle_t panel;
/* One line as the SSD1306 takes it: a 128-byte page, bit 0 the top pixel of a column. */
static uint8_t page[ANET_SCREEN_PANEL_WIDTH];

uint8_t anet_screen_panel_start(void) {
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
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  if (i2c_master_probe(bus, ANET_CHAT_DISPLAY_ADDRESS, PROBE_TIMEOUT_MS) != ESP_OK) {
    return ANET_CHAT_LINK_SCREEN_ABSENT;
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
      esp_lcd_new_panel_ssd1306(io, &panel_config, &panel) != ESP_OK ||
      esp_lcd_panel_reset(panel) != ESP_OK || esp_lcd_panel_init(panel) != ESP_OK ||
      esp_lcd_panel_mirror(panel, true, true) != ESP_OK) {
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  memset(page, 0, sizeof(page));
  for (int line = 0; line < ANET_SCREEN_PANEL_LINES; ++line) {
    if (esp_lcd_panel_draw_bitmap(panel, 0, line * 8, ANET_SCREEN_PANEL_WIDTH, line * 8 + 8,
                                  page) != ESP_OK) {
      return ANET_CHAT_LINK_SCREEN_FAILED;
    }
  }
  if (esp_lcd_panel_disp_on_off(panel, true) != ESP_OK) {
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  return ANET_CHAT_LINK_SCREEN_WORKING;
}

/* A screen gone from the I2C bus refuses the next line itself, so there is nothing to ask. */
bool anet_screen_panel_answers(void) { return true; }

bool anet_screen_panel_draw_line(int line, const char* text, bool abnormal) {
  (void)abnormal;
  memset(page, 0, sizeof(page));
  for (int column = 0; text[column] != '\0' &&
                       (column + 1) * ANET_SCREEN_FONT_WIDTH <= ANET_SCREEN_PANEL_WIDTH;
       ++column) {
    const unsigned char character = (unsigned char)text[column];
    if (character < ANET_SCREEN_FONT_FIRST ||
        character >= ANET_SCREEN_FONT_FIRST + ANET_SCREEN_FONT_GLYPHS) {
      continue;
    }
    memcpy(&page[column * ANET_SCREEN_FONT_WIDTH],
           anet_screen_font[character - ANET_SCREEN_FONT_FIRST], ANET_SCREEN_FONT_WIDTH);
  }
  return esp_lcd_panel_draw_bitmap(panel, 0, line * 8, ANET_SCREEN_PANEL_WIDTH, line * 8 + 8,
                                   page) == ESP_OK;
}
