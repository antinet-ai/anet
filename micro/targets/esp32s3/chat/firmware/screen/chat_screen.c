#include "chat_screen.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "esp_timer.h"
#include "screen_font.h"
#include "screen_panel.h"

#define SCREEN_COLUMNS (ANET_SCREEN_PANEL_WIDTH / ANET_SCREEN_FONT_WIDTH)
#define SCREEN_ROWS ANET_SCREEN_PANEL_LINES
#define REPLY_ROWS (SCREEN_ROWS - 2)
#define REDRAW_INTERVAL_US 500000

typedef struct {
  uint8_t state;
  char header[SCREEN_COLUMNS + 1];
  /* The header names an abnormal state (SCR-8). */
  bool header_abnormal;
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
  /* What each line of the screen shows, so a redraw sends only the lines that changed. */
  char drawn[SCREEN_ROWS][SCREEN_COLUMNS + 1];
  bool drawn_abnormal[SCREEN_ROWS];
} Screen;

static Screen screen = {.state = ANET_CHAT_LINK_SCREEN_ABSENT};

static bool Working(void) { return screen.state == ANET_CHAT_LINK_SCREEN_WORKING; }

static void SetHeader(const char* state) {
  snprintf(screen.header, sizeof(screen.header), "%s", state);
  screen.header_abnormal = false;
  screen.changed = true;
}

static void SetAbnormalHeader(const char* state) {
  SetHeader(state);
  screen.header_abnormal = true;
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

static void Footer(char footer[SCREEN_COLUMNS + 1]) {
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
  memset(footer, ' ', SCREEN_COLUMNS);
  footer[SCREEN_COLUMNS] = '\0';
  const size_t context_length = strlen(context);
  memcpy(footer, speed, strlen(speed));
  memcpy(&footer[SCREEN_COLUMNS - context_length], context, context_length);
}

/* Sends the lines whose text or colour changed since the last redraw; a screen that stops
 * answering or refuses a line is failed and never drawn again (SCR-4). */
static void Draw(void) {
  screen.drawn_at = esp_timer_get_time();
  screen.changed = false;
  if (!anet_screen_panel_answers()) {
    screen.state = ANET_CHAT_LINK_SCREEN_FAILED;
    return;
  }
  char footer[SCREEN_COLUMNS + 1];
  Footer(footer);
  for (int row = 0; row < SCREEN_ROWS; ++row) {
    const char* text = row == 0                 ? screen.header
                       : row == SCREEN_ROWS - 1 ? footer
                                                : screen.reply[row - 1];
    const bool abnormal = row == 0 && screen.header_abnormal;
    if (strcmp(text, screen.drawn[row]) == 0 && abnormal == screen.drawn_abnormal[row]) {
      continue;
    }
    if (!anet_screen_panel_draw_line(row, text, abnormal)) {
      screen.state = ANET_CHAT_LINK_SCREEN_FAILED;
      return;
    }
    snprintf(screen.drawn[row], sizeof(screen.drawn[row]), "%s", text);
    screen.drawn_abnormal[row] = abnormal;
  }
}

void anet_chat_screen_start(void) {
  screen.state = anet_screen_panel_start();
  if (!Working()) {
    return;
  }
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
        SetAbnormalHeader("no model");
        AddWords(event->reason);
        SetContext(0, 0);
      }
      break;
    case ANET_CHAT_LINK_EVENT_READING:
      SetHeader("reading");
      ClearReply();
      AddText(event->text, event->text_size);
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

void anet_chat_screen_note_abnormal(const char* state) {
  if (Working()) {
    SetAbnormalHeader(state);
  }
}

uint8_t anet_chat_screen_state(void* context) {
  (void)context;
  return screen.state;
}
