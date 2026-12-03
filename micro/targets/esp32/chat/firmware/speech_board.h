/* The story board's voice (specs/0125): the text the screen shows of each story, spoken a
 * sentence at a time on core 1 through the DAC on GPIO26, which feeds the board's speaker
 * amplifier. The story service on core 0 hands text over and waits while speech is behind. */
#ifndef ANET_SPEECH_BOARD_H_
#define ANET_SPEECH_BOARD_H_

#include <stdbool.h>

#include "chat_link.h"

/* Starts the DAC and the speech task; stops the board naming the call when either fails (SPK-7). */
void anet_speech_board_start(void);

/* Takes a story's opening and its text from the chat link's events; a new story drops what is left
 * of the last one. Never blocks. */
void anet_speech_board_observe(const anet_chat_link_event* event);

/* More story text is waiting than the writer may run ahead of the voice (SPK-5). */
bool anet_speech_board_behind(void);

/* Text is waiting or being spoken. */
bool anet_speech_board_busy(void);

#endif  // ANET_SPEECH_BOARD_H_
