#include <cstring>

#include "chat_link_internal.h"

namespace anet_chat_service {

using anet_micro_link::ByteReader;
using anet_micro_link::ByteWriter;

namespace {

constexpr uint8_t kPartText = 0;
constexpr uint8_t kPartRecord = 1;
constexpr uint8_t kPartPrompt = 2;

// What one reply's callbacks share.
struct Turn {
  ::anet_chat_link* link;
  uint32_t sequence;
  const anet_chat_turn_stats* stats;
  uint64_t prompt_started;
  uint64_t prompt_ended;
  bool prompt_sent;
  // Set for a story written with no host (specs/0124): nothing is sent, and the reply stops when
  // this says the host has started talking.
  int (*interrupted)(void* context);
  void* interrupted_context;
};

bool Alone(const Turn* turn) { return turn->interrupted != nullptr; }

// Once a reply's prompt is read, the host learns its size before any text (specs/0073, DGW-13).
void SendPromptOnce(Turn* turn) {
  ::anet_chat_link* link = turn->link;
  if (turn->prompt_sent || link->send_failed) {
    return;
  }
  turn->prompt_sent = true;
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U8(kPartPrompt);
  writer.U32(static_cast<uint32_t>(turn->stats->prompt_tokens));
  writer.U32(static_cast<uint32_t>(link->dialogue.n_hist));
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_CHAT), turn->sequence,
             writer.Size());
}

// Each piece of reply text goes to the host as soon as it is a whole UTF-8 character (ES3C-5).
void SendText(void* context, const uint8_t* bytes, int count) {
  Turn* turn = static_cast<Turn*>(context);
  ::anet_chat_link* link = turn->link;
  if (count <= 0 || (!Alone(turn) && link->send_failed)) {
    return;
  }
  anet_chat_link_event event{};
  event.kind = ANET_CHAT_LINK_EVENT_TEXT;
  event.text = bytes;
  event.text_size = static_cast<size_t>(count);
  if (Alone(turn)) {
    Observe(link, event);
    return;
  }
  SendPromptOnce(turn);
  if (link->send_failed) {
    return;
  }
  Observe(link, event);
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U8(kPartText);
  writer.Bytes(bytes, static_cast<size_t>(count));
  if (writer.Failed()) {
    link->send_failed = true;
    return;
  }
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_CHAT), turn->sequence,
             writer.Size());
}

// Called after every forward step of a turn: each step restarts the watchdog's bound (ES3C-7),
// and a byte from the host or a host that is gone stops the reply; a story written alone stops
// when the host starts talking, its bytes left for the serve loop (specs/0124, ALN-3).
int AfterStep(void* context) {
  Turn* turn = static_cast<Turn*>(context);
  const anet_chat_link_platform& platform = turn->link->platform;
  platform.watch_step(platform.context);
  if (turn->stats->new_tokens == 0) {
    turn->prompt_ended = platform.now_microseconds(platform.context);
  }
  if (Alone(turn)) {
    return turn->interrupted(turn->interrupted_context) != 0 ? 1 : 0;
  }
  return turn->link->send_failed || platform.stop_requested(platform.context) != 0 ? 1 : 0;
}

uint8_t ReplyEnd(int stop) {
  switch (stop) {
    case ANET_CHAT_STOP_MAXNEW: return ANET_CHAT_LINK_END_TOKEN_LIMIT;
    case ANET_CHAT_STOP_CTX: return ANET_CHAT_LINK_END_FULL_CONTEXT;
    case ANET_CHAT_STOP_ABORT: return ANET_CHAT_LINK_END_STOP_REQUEST;
    default: return ANET_CHAT_LINK_END_OF_TURN;
  }
}

uint32_t TokensPerSecondTimesThousand(int tokens, uint32_t microseconds) {
  if (tokens <= 0 || microseconds == 0) {
    return 0;
  }
  const uint64_t rate = static_cast<uint64_t>(tokens) * 1000000000ULL / microseconds;
  return rate > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(rate);
}

uint32_t Clamp32(uint64_t value) {
  return value > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(value);
}

void ObserveContext(const ::anet_chat_link* link, anet_chat_link_event_kind kind,
                    uint32_t tokens_per_second_times_1000) {
  anet_chat_link_event event{};
  event.kind = kind;
  event.tokens_per_second_times_1000 = tokens_per_second_times_1000;
  event.context_used = static_cast<uint32_t>(link->dialogue.n_hist);
  event.context_size = static_cast<uint32_t>(link->buffers.seq_len);
  Observe(link, event);
}

// What one finished turn measured.
struct TurnFigures {
  uint32_t prompt_microseconds;
  uint32_t reply_microseconds;
  uint32_t tokens_per_second_times_1000;
};

// Runs one turn on `text`, telling the screen it is read and timing it; the turn's result as
// anet_dialogue_turn gives it. A failed turn resets the conversation and the screen hears of it.
int RunTurn(::anet_chat_link* link, const uint8_t* text, size_t size, Turn* turn,
            anet_chat_turn_stats* stats, TurnFigures* figures) {
  const anet_chat_link_platform& platform = link->platform;
  turn->prompt_started = platform.now_microseconds(platform.context);
  turn->prompt_ended = turn->prompt_started;
  anet_chat_link_event reading{};
  reading.kind = ANET_CHAT_LINK_EVENT_READING;
  // A story's opening is part of the text a screen shows (specs/0123); a chat message is not.
  if (link->dialogue.completion) {
    reading.text = text;
    reading.text_size = size;
  }
  Observe(link, reading);
  platform.watch_begin(platform.context);
  const int result = anet_dialogue_turn(&link->dialogue, reinterpret_cast<const char*>(text), size,
                                        SendText, AfterStep, turn, stats);
  platform.watch_end(platform.context);
  const uint64_t ended = platform.now_microseconds(platform.context);
  figures->prompt_microseconds = Clamp32(turn->prompt_ended - turn->prompt_started);
  figures->reply_microseconds = Clamp32(ended - turn->prompt_ended);
  figures->tokens_per_second_times_1000 =
      TokensPerSecondTimesThousand(stats->new_tokens, figures->reply_microseconds);
  if (result < 0) {
    anet_dialogue_reset(&link->dialogue);
    ObserveContext(link, ANET_CHAT_LINK_EVENT_RESET, 0);
  } else {
    ObserveContext(link, ANET_CHAT_LINK_EVENT_REPLY_END, figures->tokens_per_second_times_1000);
  }
  return result;
}

}  // namespace

bool HandleChat(::anet_chat_link* link, uint32_t sequence, ByteReader* reader, Failure* failure) {
  size_t size = 0;
  const uint8_t* text = reader->Rest(&size);
  if (!link->serving) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL, link->reason};
    return false;
  }
  if (size == 0 || size > ANET_CHAT_LINK_MAX_TEXT) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "a message must hold 1 to 1024 bytes"};
    return false;
  }
  anet_chat_turn_stats stats{};
  Turn turn{link, sequence, &stats, 0, 0, false, nullptr, nullptr};
  TurnFigures figures{};
  if (RunTurn(link, text, size, &turn, &stats, &figures) < 0) {
    *failure = {ANET_MICRO_LINK_ERROR_INFERENCE,
                "the model failed while replying; the conversation was reset"};
    return false;
  }
  if (stats.stop == ANET_CHAT_STOP_TOOLONG) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD,
                "the message does not fit the context even with every earlier turn dropped"};
    return false;
  }
  SendPromptOnce(&turn);
  if (link->send_failed) {
    return true;
  }
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U8(kPartRecord);
  WriteRecordOrigin(link, &writer);
  writer.Bytes(link->model_sha256, sizeof(link->model_sha256));
  writer.U32(static_cast<uint32_t>(stats.prompt_tokens));
  writer.U32(static_cast<uint32_t>(stats.new_tokens));
  writer.U32(figures.prompt_microseconds);
  writer.U32(figures.reply_microseconds);
  writer.U32(figures.tokens_per_second_times_1000);
  writer.U32(static_cast<uint32_t>(link->dialogue.n_hist));
  writer.U32(static_cast<uint32_t>(link->buffers.seq_len));
  writer.U32(static_cast<uint32_t>(stats.dropped_turns));
  writer.U8(ReplyEnd(stats.stop));
  writer.U32(anet_dialogue_hist_fnv1a(&link->dialogue));
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_CHAT), sequence, writer.Size());
  return true;
}

bool HandleChatReset(::anet_chat_link* link, uint32_t sequence, ByteReader* reader,
                     Failure* failure) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "a reset carries no payload"};
    return false;
  }
  if (!link->serving) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL, link->reason};
    return false;
  }
  anet_dialogue_reset(&link->dialogue);
  ObserveContext(link, ANET_CHAT_LINK_EVENT_RESET, 0);
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U32(static_cast<uint32_t>(link->dialogue.n_hist));
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_CHAT_RESET), sequence,
             writer.Size());
  return true;
}

}  // namespace anet_chat_service

extern "C" anet_chat_link_alone_result anet_chat_link_write_alone(
    anet_chat_link* link, const char* text, size_t size, int (*interrupted)(void* context),
    void* interrupted_context, anet_chat_link_alone_story* story) {
  using namespace anet_chat_service;
  *story = anet_chat_link_alone_story{};
  if (!link->serving) {
    return ANET_CHAT_LINK_ALONE_NOT_SERVED;
  }
  if (!link->dialogue.completion) {
    return ANET_CHAT_LINK_ALONE_NOT_COMPLETION;
  }
  if (size == 0 || size > ANET_CHAT_LINK_MAX_TEXT || interrupted == nullptr) {
    return ANET_CHAT_LINK_ALONE_BAD_REQUEST;
  }
  anet_chat_turn_stats stats{};
  Turn turn{link, 0, &stats, 0, 0, false, interrupted, interrupted_context};
  TurnFigures figures{};
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(text);
  if (RunTurn(link, bytes, size, &turn, &stats, &figures) < 0 ||
      stats.stop == ANET_CHAT_STOP_TOOLONG) {
    return ANET_CHAT_LINK_ALONE_FAILED;
  }
  story->new_tokens = static_cast<uint32_t>(stats.new_tokens);
  story->tokens_per_second_times_1000 = figures.tokens_per_second_times_1000;
  story->history_fnv1a = anet_dialogue_hist_fnv1a(&link->dialogue);
  story->end = ReplyEnd(stats.stop);
  return ANET_CHAT_LINK_ALONE_WRITTEN;
}
