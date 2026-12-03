/* One status screen controller (specs/0121): starts the screen, says whether it still answers and
 * draws one text line of 8 pixels at a time. chat_screen.c holds the text; the build compiles the
 * one back end ANET_CHAT_DISPLAY names. */
#ifndef ANET_SCREEN_PANEL_H_
#define ANET_SCREEN_PANEL_H_

#include <stdbool.h>
#include <stdint.h>

#define ANET_CHAT_DISPLAY_SSD1306 1
#define ANET_CHAT_DISPLAY_ST7735S 2
#define ANET_CHAT_DISPLAY_TFT320X240 3

/* The width in font pixels and the height in 8-pixel text lines; the 320 x 240 TFT draws each
 * font pixel as 2 x 2 (specs/0123), so its text is 160 font pixels wide and 15 lines tall. */
#if ANET_CHAT_DISPLAY == ANET_CHAT_DISPLAY_SSD1306
#define ANET_SCREEN_PANEL_WIDTH 128
#define ANET_SCREEN_PANEL_LINES 8
#elif ANET_CHAT_DISPLAY == ANET_CHAT_DISPLAY_ST7735S
#define ANET_SCREEN_PANEL_WIDTH 128
#define ANET_SCREEN_PANEL_LINES 16
#elif ANET_CHAT_DISPLAY == ANET_CHAT_DISPLAY_TFT320X240
#define ANET_SCREEN_PANEL_WIDTH 160
#define ANET_SCREEN_PANEL_LINES 15
#else
#error "ANET_CHAT_DISPLAY names no screen controller"
#endif

/* Starts the screen blank: an anet_chat_link_screen_state, WORKING, ABSENT or FAILED (SCR-4). */
uint8_t anet_screen_panel_start(void);

/* Whether the screen still answers, asked before each redraw. */
bool anet_screen_panel_answers(void);

/* Draws one line of text from the left edge, the rest of the line blank; an abnormal line is drawn
 * in the abnormal colour where the screen has one (SCR-8). False when the screen did not take it. */
bool anet_screen_panel_draw_line(int line, const char* text, bool abnormal);

#endif  // ANET_SCREEN_PANEL_H_
