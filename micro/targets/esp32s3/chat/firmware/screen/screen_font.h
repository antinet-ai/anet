// The chat screen's font (specs/0121, SCR-2): printable ASCII from 0x20, one 6 x 8 cell each,
// column by column with bit 0 the top row, as an SSD1306 page takes it.
#ifndef ANET_SCREEN_FONT_H_
#define ANET_SCREEN_FONT_H_

#include <stdint.h>

#define ANET_SCREEN_FONT_FIRST 0x20
#define ANET_SCREEN_FONT_GLYPHS 95
#define ANET_SCREEN_FONT_WIDTH 6

extern const uint8_t anet_screen_font[ANET_SCREEN_FONT_GLYPHS][ANET_SCREEN_FONT_WIDTH];

#endif  // ANET_SCREEN_FONT_H_
