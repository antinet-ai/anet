/* The chat board's status screen (specs/0121): an SSD1306 128 x 64 over I2C showing the model's
 * state, the reply's last lines, and the last reply's speed and context. Everything here runs on
 * the service task, so nothing is locked. */
#ifndef ANET_CHAT_SCREEN_H_
#define ANET_CHAT_SCREEN_H_

#include <stdint.h>

#include "chat_link.h"
#include "freertos/FreeRTOS.h"

/* Finds the screen on the build's pins and address and shows "starting"; a screen that does not
 * answer leaves the board without one (SCR-4). */
void anet_chat_screen_start(void);

/* The chat link's observer: notes what changed, and draws nothing itself. */
void anet_chat_screen_observe(void* context, const anet_chat_link_event* event);

/* Draws what changed when the last drawing is at least 500 ms old (SCR-3). Called between
 * generation steps and while the service waits for the host. */
void anet_chat_screen_draw_if_due(void);

/* How long the service may wait for the host before a pending change is due to be drawn. */
TickType_t anet_chat_screen_wait_ticks(void);

/* An anet_chat_link_screen_state, for the information record (SCR-5). */
uint8_t anet_chat_screen_state(void* context);

#endif  // ANET_CHAT_SCREEN_H_
