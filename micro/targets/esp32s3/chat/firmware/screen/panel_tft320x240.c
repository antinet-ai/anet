/* The 320 x 240 SPI colour TFT built onto the original ESP32 board of specs/0123: an ST7789 wired to
 * HSPI's own pins (MOSI 13, SCLK 14, CS 15), RS to GPIO2 and the backlight to GPIO27, its reset tied
 * to the chip's own, so it is reset in software. Found on the board on 2026-12-02: every ID read
 * returns zeros (its data-out line is not wired), the backlight is GPIO27, not the GPIO21 other
 * boards of this kind use, the picture is upright and unmirrored with MY, MX and MV set, and its
 * colours are right without inversion. With nothing to read
 * back, the screen cannot say whether it is there. Each font pixel is drawn as 2 x 2, giving 26
 * characters by 15 lines in landscape. */
#include <stddef.h>
#include <string.h>

#include "chat_link.h"
#include "driver/gpio.h"
#include "driver/spi_master.h"
#include "esp_attr.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "screen_font.h"
#include "screen_panel.h"

#define PIN_MOSI 13
#define PIN_SCLK 14
#define PIN_CS 15
#define PIN_DC 2
#define PIN_BACKLIGHT 27

/* ST7789 datasheet limits: a write cycle of at least 16 ns, and 120 ms after a software reset or
 * SLPOUT. The SPI driver picks the divider of its 80 MHz source closest to the clock asked for, so
 * a whole division under the limit is asked for. */
#define WRITE_HZ (80000000 / 2)
#define WAKE_MS 120

#define COMMAND_SWRESET 0x01
#define COMMAND_SLPOUT 0x11
#define COMMAND_DISPON 0x29
#define COMMAND_CASET 0x2A
#define COMMAND_RASET 0x2B
#define COMMAND_RAMWR 0x2C
#define COMMAND_MADCTL 0x36
#define COMMAND_COLMOD 0x3A
#define COLMOD_16_BIT 0x55
/* Landscape, upright and unmirrored on this board, with the panel's colour filter order (BGR): MY,
 * MX, MV and BGR. */
#define MADCTL_VALUE 0xE8

#define SCREEN_WIDTH 320
#define SCREEN_HEIGHT 240
#define SCALE 2
#define LINE_HEIGHT (8 * SCALE)

/* RGB565 on black: light grey text, amber for an abnormal state (specs/0121 SCR-8). */
#define COLOUR_TEXT 0xCE59
#define COLOUR_ABNORMAL 0xFD80

static spi_device_handle_t writer;
/* One text line of RGB565 pixels, high byte first; DMA reads it. */
static DMA_ATTR uint8_t line_pixels[SCREEN_WIDTH * LINE_HEIGHT * 2];

static void Select(bool selected) { gpio_set_level(PIN_CS, selected ? 0 : 1); }

static void DataFollows(bool data) { gpio_set_level(PIN_DC, data ? 1 : 0); }

static bool Send(const uint8_t* bytes, size_t size) {
  spi_transaction_t transaction = {.length = size * 8};
  if (size <= sizeof(transaction.tx_data)) {
    transaction.flags = SPI_TRANS_USE_TXDATA;
    memcpy(transaction.tx_data, bytes, size);
  } else {
    transaction.tx_buffer = bytes;
  }
  return spi_device_polling_transmit(writer, &transaction) == ESP_OK;
}

static bool Command(uint8_t command, const uint8_t* parameters, size_t size) {
  DataFollows(false);
  if (!Send(&command, 1)) {
    return false;
  }
  DataFollows(true);
  return size == 0 || Send(parameters, size);
}

static bool SelectedCommand(uint8_t command, const uint8_t* parameters, size_t size) {
  Select(true);
  const bool sent = Command(command, parameters, size);
  Select(false);
  return sent;
}

static bool Window(int column, int row, int columns, int rows) {
  const int last_column = column + columns - 1;
  const int last_row = row + rows - 1;
  const uint8_t columns_parameter[] = {(uint8_t)(column >> 8), (uint8_t)column,
                                       (uint8_t)(last_column >> 8), (uint8_t)last_column};
  const uint8_t rows_parameter[] = {(uint8_t)(row >> 8), (uint8_t)row, (uint8_t)(last_row >> 8),
                                    (uint8_t)last_row};
  return Command(COMMAND_CASET, columns_parameter, sizeof(columns_parameter)) &&
         Command(COMMAND_RASET, rows_parameter, sizeof(rows_parameter)) &&
         Command(COMMAND_RAMWR, NULL, 0);
}

/* vTaskDelay waits up to one tick less than it is asked, so one more tick keeps the full wait. */
static void Wait(int milliseconds) { vTaskDelay(pdMS_TO_TICKS(milliseconds) + 1); }

static bool Clear(void) {
  memset(line_pixels, 0, sizeof(line_pixels));
  Select(true);
  bool sent = Window(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
  for (int row = 0; sent && row < SCREEN_HEIGHT; row += LINE_HEIGHT) {
    sent = Send(line_pixels, sizeof(line_pixels));
  }
  Select(false);
  return sent;
}

uint8_t anet_screen_panel_start(void) {
  const gpio_config_t outputs = {
      .pin_bit_mask = (1ULL << PIN_CS) | (1ULL << PIN_DC) | (1ULL << PIN_BACKLIGHT),
      .mode = GPIO_MODE_OUTPUT,
  };
  const spi_bus_config_t bus = {
      .mosi_io_num = PIN_MOSI,
      .miso_io_num = -1,
      .sclk_io_num = PIN_SCLK,
      .quadwp_io_num = -1,
      .quadhd_io_num = -1,
      .max_transfer_sz = sizeof(line_pixels),
  };
  const spi_device_interface_config_t writer_config = {
      .mode = 0, .clock_speed_hz = WRITE_HZ, .spics_io_num = -1, .queue_size = 1};
  if (gpio_config(&outputs) != ESP_OK || gpio_set_level(PIN_CS, 1) != ESP_OK ||
      gpio_set_level(PIN_BACKLIGHT, 0) != ESP_OK ||
      spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO) != ESP_OK ||
      spi_bus_add_device(SPI2_HOST, &writer_config, &writer) != ESP_OK) {
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  const uint8_t colmod = COLMOD_16_BIT;
  const uint8_t madctl = MADCTL_VALUE;
  bool started = SelectedCommand(COMMAND_SWRESET, NULL, 0);
  Wait(WAKE_MS);
  started = started && SelectedCommand(COMMAND_SLPOUT, NULL, 0);
  Wait(WAKE_MS);
  started = started && SelectedCommand(COMMAND_COLMOD, &colmod, 1) &&
            SelectedCommand(COMMAND_MADCTL, &madctl, 1) &&
            Clear() && SelectedCommand(COMMAND_DISPON, NULL, 0) &&
            gpio_set_level(PIN_BACKLIGHT, 1) == ESP_OK;
  return started ? ANET_CHAT_LINK_SCREEN_WORKING : ANET_CHAT_LINK_SCREEN_FAILED;
}

/* The board does not wire the screen's data-out line, so there is nothing to read back; a write
 * that the SPI driver takes is all that can be known. */
bool anet_screen_panel_answers(void) { return true; }

static void PutPixel(int x, int y, uint16_t colour) {
  const size_t at = ((size_t)y * SCREEN_WIDTH + (size_t)x) * 2;
  line_pixels[at] = (uint8_t)(colour >> 8);
  line_pixels[at + 1] = (uint8_t)colour;
}

bool anet_screen_panel_draw_line(int line, const char* text, bool abnormal) {
  const uint16_t colour = abnormal ? COLOUR_ABNORMAL : COLOUR_TEXT;
  memset(line_pixels, 0, sizeof(line_pixels));
  for (int column = 0; text[column] != '\0' &&
                       (column + 1) * ANET_SCREEN_FONT_WIDTH <= ANET_SCREEN_PANEL_WIDTH;
       ++column) {
    const unsigned char character = (unsigned char)text[column];
    if (character < ANET_SCREEN_FONT_FIRST ||
        character >= ANET_SCREEN_FONT_FIRST + ANET_SCREEN_FONT_GLYPHS) {
      continue;
    }
    const uint8_t* glyph = anet_screen_font[character - ANET_SCREEN_FONT_FIRST];
    for (int x = 0; x < ANET_SCREEN_FONT_WIDTH; ++x) {
      for (int y = 0; y < 8; ++y) {
        if (!((glyph[x] >> y) & 1)) {
          continue;
        }
        const int left = (column * ANET_SCREEN_FONT_WIDTH + x) * SCALE;
        for (int dy = 0; dy < SCALE; ++dy) {
          for (int dx = 0; dx < SCALE; ++dx) {
            PutPixel(left + dx, y * SCALE + dy, colour);
          }
        }
      }
    }
  }
  Select(true);
  const bool drawn = Window(0, line * LINE_HEIGHT, SCREEN_WIDTH, LINE_HEIGHT) &&
                     Send(line_pixels, sizeof(line_pixels));
  Select(false);
  return drawn;
}
