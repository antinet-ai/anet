#include <stddef.h>
#include <string.h>

#include "chat_link.h"
#include "driver/gpio.h"
#include "driver/spi_master.h"
#include "esp_attr.h"
#include "esp_rom_sys.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "screen_font.h"
#include "screen_panel.h"

/* The ST7735S V1.1 datasheet's limits (specs/0121 SCR-9): a write clock cycle of at least 66 ns
 * and a read clock cycle of at least 150 ns (section 8.4), a reset pulse of at least 10 us and
 * 120 ms before the next command after a reset or SLPOUT (sections 9.17 and 10.1.12). */
#define WRITE_CLOCK_LIMIT_HZ 15000000
#define READ_CLOCK_LIMIT_HZ 6600000
/* The SPI driver picks the divider of its 80 MHz source closest to the clock asked for, which can
 * be above it (16 MHz for 15 MHz), so the clocks asked for are whole divisions under the limits. */
#define WRITE_CLOCK_HZ (80000000 / 6)
#define READ_CLOCK_HZ (80000000 / 13)
#define RESET_PULSE_US 20
#define WAKE_MS 120

#define COMMAND_SLPOUT 0x11
#define COMMAND_DISPON 0x29
#define COMMAND_CASET 0x2A
#define COMMAND_RASET 0x2B
#define COMMAND_RAMWR 0x2C
#define COMMAND_MADCTL 0x36
#define COMMAND_COLMOD 0x3A
#define COMMAND_RDID1 0xDA
#define COLMOD_16_BIT 0x05
/* RDID1's value after power-on and after every reset (section 10.1.34). */
#define MANUFACTURER_ID 0x7C

/* The controller's RAM is 132 x 162 (section 9.9); the MAR1441 shows a 128 x 128 window of it at
 * this offset, in this scan order and colour order, as measured on the module (specs/0121). */
#define RAM_COLUMNS 132
#define RAM_ROWS 162
#define PANEL_COLUMN_OFFSET 2
#define PANEL_ROW_OFFSET 3
#define MADCTL_VALUE 0xC8

/* RGB565 on a black background (all bytes zero): light grey text, amber for an abnormal state
 * (SCR-8). */
#define COLOUR_TEXT 0xCE59
#define COLOUR_ABNORMAL 0xFD80

#define LINE_PIXELS (ANET_SCREEN_PANEL_WIDTH * 8)

static spi_device_handle_t writer;
static spi_device_handle_t reader;
/* One text line of RGB565 pixels, high byte first as the controller takes them; DMA reads it. */
static DMA_ATTR uint8_t line_pixels[LINE_PIXELS * 2];

/* CS and RS are driven here rather than by the SPI driver, so the writer and the reader, each at
 * its own clock, address the one chip. */
static void Select(bool selected) { gpio_set_level(ANET_CHAT_DISPLAY_CS, selected ? 0 : 1); }

static void DataFollows(bool data) { gpio_set_level(ANET_CHAT_DISPLAY_DC, data ? 1 : 0); }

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

/* An 8-bit read takes no dummy clock in the 4-line serial protocol (section 9.4.4). The command
 * goes out in the transaction's command phase, since the ESP32-S3's half-duplex SPI takes no write
 * and read data phases together. */
static bool ReadManufacturerId(uint8_t* id) {
  spi_transaction_t transaction = {
      .flags = SPI_TRANS_USE_RXDATA,
      .cmd = COMMAND_RDID1,
      .rxlength = 8,
  };
  Select(true);
  DataFollows(false);
  const esp_err_t result = spi_device_polling_transmit(reader, &transaction);
  Select(false);
  *id = transaction.rx_data[0];
  return result == ESP_OK;
}

static bool WithinClockLimit(spi_device_handle_t device, int limit_hz) {
  int actual_khz = 0;
  return spi_device_get_actual_freq(device, &actual_khz) == ESP_OK &&
         (int64_t)actual_khz * 1000 <= limit_hz;
}

/* vTaskDelay waits up to one tick less than it is asked, so one more tick keeps the full wait. */
static void Wait(int milliseconds) { vTaskDelay(pdMS_TO_TICKS(milliseconds) + 1); }

static bool ClearRam(void) {
  memset(line_pixels, 0, sizeof(line_pixels));
  Select(true);
  bool sent = Window(0, 0, RAM_COLUMNS, RAM_ROWS);
  for (size_t left = (size_t)RAM_COLUMNS * RAM_ROWS * 2; sent && left > 0;) {
    const size_t size = left < sizeof(line_pixels) ? left : sizeof(line_pixels);
    sent = Send(line_pixels, size);
    left -= size;
  }
  Select(false);
  return sent;
}

uint8_t anet_screen_panel_start(void) {
  const gpio_config_t outputs = {
      .pin_bit_mask = (1ULL << ANET_CHAT_DISPLAY_CS) | (1ULL << ANET_CHAT_DISPLAY_DC) |
                      (1ULL << ANET_CHAT_DISPLAY_RST),
      .mode = GPIO_MODE_OUTPUT,
  };
  const spi_bus_config_t bus = {
      .mosi_io_num = ANET_CHAT_DISPLAY_SDI,
      .miso_io_num = -1,
      .sclk_io_num = ANET_CHAT_DISPLAY_CLK,
      .quadwp_io_num = -1,
      .quadhd_io_num = -1,
      .max_transfer_sz = sizeof(line_pixels),
  };
  const spi_device_interface_config_t writer_config = {
      .mode = 0,
      .clock_speed_hz = WRITE_CLOCK_HZ,
      .spics_io_num = -1,
      .queue_size = 1,
  };
  // The module brings out one data line, so the read turns it around (SPI_DEVICE_3WIRE).
  const spi_device_interface_config_t reader_config = {
      .mode = 0,
      .command_bits = 8,
      .clock_speed_hz = READ_CLOCK_HZ,
      .spics_io_num = -1,
      .queue_size = 1,
      .flags = SPI_DEVICE_3WIRE | SPI_DEVICE_HALFDUPLEX,
  };
  if (gpio_config(&outputs) != ESP_OK || gpio_set_level(ANET_CHAT_DISPLAY_CS, 1) != ESP_OK ||
      gpio_set_level(ANET_CHAT_DISPLAY_RST, 1) != ESP_OK ||
      spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO) != ESP_OK ||
      spi_bus_add_device(SPI2_HOST, &writer_config, &writer) != ESP_OK ||
      spi_bus_add_device(SPI2_HOST, &reader_config, &reader) != ESP_OK ||
      !WithinClockLimit(writer, WRITE_CLOCK_LIMIT_HZ) ||
      !WithinClockLimit(reader, READ_CLOCK_LIMIT_HZ)) {
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  gpio_set_level(ANET_CHAT_DISPLAY_RST, 0);
  esp_rom_delay_us(RESET_PULSE_US);
  gpio_set_level(ANET_CHAT_DISPLAY_RST, 1);
  Wait(WAKE_MS);
  uint8_t id = 0;
  if (!ReadManufacturerId(&id)) {
    return ANET_CHAT_LINK_SCREEN_FAILED;
  }
  if (id != MANUFACTURER_ID) {
    return ANET_CHAT_LINK_SCREEN_ABSENT;
  }
  const uint8_t colmod = COLMOD_16_BIT;
  const uint8_t madctl = MADCTL_VALUE;
  Select(true);
  bool started = Command(COMMAND_SLPOUT, NULL, 0);
  Select(false);
  Wait(WAKE_MS);
  Select(true);
  started = started && Command(COMMAND_COLMOD, &colmod, 1) && Command(COMMAND_MADCTL, &madctl, 1);
  Select(false);
  started = started && ClearRam();
  Select(true);
  started = started && Command(COMMAND_DISPON, NULL, 0);
  Select(false);
  return started ? ANET_CHAT_LINK_SCREEN_WORKING : ANET_CHAT_LINK_SCREEN_FAILED;
}

/* An SPI write succeeds whether or not a screen is there, so the controller's ID is read. */
bool anet_screen_panel_answers(void) {
  uint8_t id = 0;
  return ReadManufacturerId(&id) && id == MANUFACTURER_ID;
}

static void PutPixel(int x, int y, uint16_t colour) {
  const size_t at = ((size_t)y * ANET_SCREEN_PANEL_WIDTH + (size_t)x) * 2;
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
        if ((glyph[x] >> y) & 1) {
          PutPixel(column * ANET_SCREEN_FONT_WIDTH + x, y, colour);
        }
      }
    }
  }
  Select(true);
  const bool drawn = Window(PANEL_COLUMN_OFFSET, PANEL_ROW_OFFSET + line * 8,
                            ANET_SCREEN_PANEL_WIDTH, 8) &&
                     Send(line_pixels, sizeof(line_pixels));
  Select(false);
  return drawn;
}
