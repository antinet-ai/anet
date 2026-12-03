// The chat service's checks on the host (specs/0113, ES3C-4 to ES3C-8), with Antinet Codon Beta:
//
//   anet_chat_tests <model file> [<story model file> <story openings file>]
//
// With a story model, the stories written with no host are checked too (specs/0124).
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "chat_session.h"

namespace anet_chat_test {
namespace {

std::vector<uint8_t> loaded_model;
std::vector<uint8_t> loaded_story_model;
std::vector<std::string> story_openings;

int NeverInterrupted(void* context) {
  (void)context;
  return 0;
}

int AlwaysInterrupted(void* context) {
  (void)context;
  return 1;
}

std::vector<uint8_t> Text(const std::string& text) {
  return std::vector<uint8_t>(text.begin(), text.end());
}

// A board that already holds the model signed with `seed_byte`, as a finished upload leaves it.
void StoreSigned(Session* session, const std::vector<uint8_t>& model, uint8_t seed_byte) {
  const Signed made = SignWith(seed_byte, model);
  session->board.StoreModel(model.data(), model.size(), made.signature);
}

Info AskInfo(Session* session) {
  const std::vector<SentFrame> frames = session->Send(ANET_MICRO_LINK_INFO, {});
  if (frames.size() != 1) {
    return Info{};
  }
  return DecodeInfo(frames[0]);
}

void ASignedModelIsServedAndRepliesStreamWithARecord() {
  Session session{MemoryBoardOptions{}};
  StoreSigned(&session, Model(), kSiteSeed);
  session.Start();
  const Info info = AskInfo(&session);
  CHAT_CHECK(info.model_state == ANET_CHAT_LINK_MODEL_SERVED);
  CHAT_CHECK(info.context_size == 512);
  CHAT_CHECK(info.reason.empty());
  CHAT_CHECK(info.text_mode == ANET_CHAT_LINK_TEXT_CHAT);
  const std::vector<SentFrame> frames = session.Send(ANET_MICRO_LINK_CHAT, Text("Hello!"));
  CHAT_CHECK(frames.size() >= 2);
  bool in_order = false;
  const Reply reply = DecodeReply(frames, &in_order);
  CHAT_CHECK(in_order);
  CHAT_CHECK(reply.recorded);
  CHAT_CHECK(!reply.text.empty());
  CHAT_CHECK(reply.target == "host");
  CHAT_CHECK(reply.reply_tokens > 0);
  CHAT_CHECK(reply.prompt_tokens > 0);
  // The prompt part comes once, before the text, and agrees with the record (DGW-13).
  CHAT_CHECK(reply.prompt_parts == 1);
  CHAT_CHECK(reply.announced_prompt_tokens == reply.prompt_tokens);
  CHAT_CHECK(reply.announced_context_used > info.context_used);
  CHAT_CHECK(reply.context_size == 512);
  CHAT_CHECK(reply.context_used > info.context_used);
  CHAT_CHECK(reply.end == ANET_CHAT_LINK_END_OF_TURN ||
             reply.end == ANET_CHAT_LINK_END_TOKEN_LIMIT);
  // Every step of the reply restarted the watchdog's bound, inside one watched turn (ES3C-7).
  CHAT_CHECK(session.board.watch_begins == 1 && session.board.watch_ends == 1);
  CHAT_CHECK(session.board.watch_steps >= reply.prompt_tokens + reply.reply_tokens - 1);
  // The same message in a new conversation gives the same reply, token for token.
  CHAT_CHECK(session.Send(ANET_MICRO_LINK_CHAT_RESET, {}).size() == 1);
  const Reply again = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Hello!")), &in_order);
  CHAT_CHECK(again.text == reply.text && again.history_fnv1a == reply.history_fnv1a);
}

void UnsignedChangedOrForeignModelsAreRefused() {
  struct Case {
    const char* name;
    uint8_t seed;
    bool change_byte;
    bool zero_signature;
  };
  const Case cases[] = {{"unsigned", kSiteSeed, false, true},
                        {"one byte changed", kSiteSeed, true, false},
                        {"signed by another key", kOtherSeed, false, false}};
  for (const Case& refused : cases) {
    Session session{MemoryBoardOptions{}};
    Signed made = SignWith(refused.seed, Model());
    if (refused.zero_signature) {
      std::memset(made.signature, 0, sizeof(made.signature));
    }
    session.board.StoreModel(Model().data(), Model().size(), made.signature);
    if (refused.change_byte) {
      session.board.ModelBytes()[Model().size() / 2] ^= 0x01;
    }
    session.Start();
    const Info info = AskInfo(&session);
    CHAT_CHECK(info.model_state == ANET_CHAT_LINK_MODEL_REFUSED);
    CHAT_CHECK(info.reason == "the model's signature does not verify");
    const std::vector<SentFrame> chat = session.Send(ANET_MICRO_LINK_CHAT, Text("Hi"));
    CHAT_CHECK(chat.size() == 1 && ErrorCode(chat[0]) == ANET_MICRO_LINK_ERROR_NO_MODEL);
    CHAT_CHECK(ErrorMessage(chat[0]) == "the model's signature does not verify");
    // The same refusal comes back over an upload.
    Session uploaded{MemoryBoardOptions{}};
    uploaded.Start();
    std::vector<uint8_t> model = Model();
    if (refused.change_byte) {
      model[model.size() / 2] ^= 0x01;
    }
    const std::vector<SentFrame> end = uploaded.Upload(model, made.signature);
    CHAT_CHECK(end.size() == 1 && ErrorCode(end[0]) == ANET_MICRO_LINK_ERROR_SIGNATURE);
    CHAT_CHECK(AskInfo(&uploaded).model_state == ANET_CHAT_LINK_MODEL_REFUSED);
    // A restart after the refused upload serves nothing either.
    uploaded.Start();
    CHAT_CHECK(AskInfo(&uploaded).model_state == ANET_CHAT_LINK_MODEL_NONE);
  }
}

void BadRequestsAreRefused() {
  Session empty{MemoryBoardOptions{}};
  empty.Start();
  std::vector<SentFrame> frames = empty.Send(ANET_MICRO_LINK_CHAT, Text("Hi"));
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_NO_MODEL);
  CHAT_CHECK(ErrorMessage(frames[0]) == "no chat model has been uploaded");

  Session session{MemoryBoardOptions{}};
  StoreSigned(&session, Model(), kSiteSeed);
  session.Start();
  frames = session.Send(ANET_MICRO_LINK_CHAT, std::vector<uint8_t>(1025, 'a'));
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_PAYLOAD);
  frames = session.Send(ANET_MICRO_LINK_CHAT, {});
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_PAYLOAD);
  // Each digit is its own token, so 1,024 digits cannot fit a 512-token context.
  frames = session.Send(ANET_MICRO_LINK_CHAT, std::vector<uint8_t>(1024, '7'));
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_PAYLOAD);
  frames = session.Send(ANET_MICRO_LINK_ROLLBACK, {});
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_NO_MODEL);
  frames = session.Send(ANET_MICRO_LINK_INFER, Text("x"));
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST);
  std::vector<uint8_t> damaged =
      anet_chat_host::Request(ANET_MICRO_LINK_CHAT, session.sequence, Text("Hi"));
  damaged[damaged.size() - 1] ^= 0xFF;
  frames = session.SendRaw(damaged);
  CHAT_CHECK(frames.size() == 1 && ErrorCode(frames[0]) == ANET_MICRO_LINK_ERROR_FRAME);
  // None of these changed the conversation: a message still gets a reply.
  bool in_order = false;
  const Reply reply = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Hi")), &in_order);
  CHAT_CHECK(in_order && reply.recorded && reply.dropped_turns == 0);
}

void AStopRequestAndTheTokenLimitEndAReply() {
  MemoryBoardOptions limited;
  limited.max_reply_tokens = 3;
  Session session{limited};
  StoreSigned(&session, Model(), kSiteSeed);
  session.Start();
  bool in_order = false;
  Reply reply =
      DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Tell me a long story.")), &in_order);
  CHAT_CHECK(in_order && reply.recorded);
  CHAT_CHECK(reply.end == ANET_CHAT_LINK_END_TOKEN_LIMIT && reply.reply_tokens == 3);

  MemoryBoardOptions stopping;
  stopping.stop_after_steps = 40;
  Session stopped{stopping};
  StoreSigned(&stopped, Model(), kSiteSeed);
  stopped.Start();
  reply = DecodeReply(stopped.Send(ANET_MICRO_LINK_CHAT, Text("Tell me a long story.")), &in_order);
  CHAT_CHECK(in_order && reply.recorded);
  CHAT_CHECK(reply.end == ANET_CHAT_LINK_END_STOP_REQUEST);
  CHAT_CHECK(reply.prompt_tokens + reply.reply_tokens <= 41);
}

void AResetStartsANewConversation() {
  Session session{MemoryBoardOptions{}};
  StoreSigned(&session, Model(), kSiteSeed);
  session.Start();
  const uint32_t system_turn = AskInfo(&session).context_used;
  bool in_order = false;
  const Reply reply = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Hi")), &in_order);
  CHAT_CHECK(reply.context_used > system_turn);
  const std::vector<SentFrame> reset = session.Send(ANET_MICRO_LINK_CHAT_RESET, {});
  CHAT_CHECK(reset.size() == 1 && reset[0].payload.size() == 4);
  const uint32_t used = static_cast<uint32_t>(reset[0].payload[0] | (reset[0].payload[1] << 8));
  CHAT_CHECK(used == system_turn);
}

void UploadsReplaceTheModelAndAStoppedUploadServesNothing() {
  Session session{MemoryBoardOptions{}};
  session.Start();
  const Signed made = SignWith(kSiteSeed, Model());
  std::vector<SentFrame> end = session.Upload(Model(), made.signature);
  CHAT_CHECK(end.size() == 1 &&
             end[0].type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_END));
  CHAT_CHECK(AskInfo(&session).model_state == ANET_CHAT_LINK_MODEL_SERVED);
  session.Start();
  CHAT_CHECK(AskInfo(&session).model_state == ANET_CHAT_LINK_MODEL_SERVED);

  // An upload stopped after two chunks leaves nothing served, now and after a restart (ES3C-8).
  session.Upload(Model(), made.signature, 2);
  Info info = AskInfo(&session);
  CHAT_CHECK(info.model_state == ANET_CHAT_LINK_MODEL_UPLOADING);
  std::vector<SentFrame> chat = session.Send(ANET_MICRO_LINK_CHAT, Text("Hi"));
  CHAT_CHECK(chat.size() == 1 && ErrorCode(chat[0]) == ANET_MICRO_LINK_ERROR_NO_MODEL);
  session.Start();
  info = AskInfo(&session);
  CHAT_CHECK(info.model_state == ANET_CHAT_LINK_MODEL_NONE);
  CHAT_CHECK(info.reason == "no chat model has been uploaded");

  // Rollback is an upload of the earlier signed version.
  end = session.Upload(Model(), made.signature);
  CHAT_CHECK(end.size() == 1 && ErrorCode(end[0]) == 0);
  bool in_order = false;
  const Reply reply = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Hi")), &in_order);
  CHAT_CHECK(in_order && reply.recorded);
}

void AFailedStateWriteServesNothingAfterRestart() {
  Session session{MemoryBoardOptions{}};
  session.Start();
  // The empty board writes no record when the upload begins, so the failed write is PUT_END's.
  session.board.fail_next_state_write = 1;
  const std::vector<SentFrame> end =
      session.Upload(Model(), SignWith(kSiteSeed, Model()).signature);
  CHAT_CHECK(end.size() == 1 && ErrorCode(end[0]) == ANET_MICRO_LINK_ERROR_STORAGE);
  CHAT_CHECK(AskInfo(&session).model_state == ANET_CHAT_LINK_MODEL_REFUSED);
  session.Start();
  CHAT_CHECK(AskInfo(&session).model_state == ANET_CHAT_LINK_MODEL_NONE);
}

void ADecisionModelIsNeitherServedNorTaken() {
  // The state record a decision firmware left: its active slot holds a runtime model.
  Session session{MemoryBoardOptions{}};
  const Signed made = SignWith(kSiteSeed, Model());
  session.board.StoreModel(Model().data(), Model().size(), made.signature,
                           ANET_MICRO_MODEL_RUNTIME);
  session.Start();
  Info info = AskInfo(&session);
  CHAT_CHECK(info.model_state == ANET_CHAT_LINK_MODEL_REFUSED);
  CHAT_CHECK(info.reason == "the stored model is not a chat model; upload a chat model");
  // An upload of any other kind is refused before anything is erased.
  std::vector<uint8_t> begin = {ANET_MICRO_MODEL_RUNTIME, 0, 0, 0, 1, 0, 0, 0};
  begin.insert(begin.end(), made.signature, made.signature + sizeof(made.signature));
  const std::vector<SentFrame> refused = session.Send(ANET_MICRO_LINK_PUT_BEGIN, begin);
  CHAT_CHECK(refused.size() == 1 && ErrorCode(refused[0]) == ANET_MICRO_LINK_ERROR_PAYLOAD);
  CHAT_CHECK(AskInfo(&session).model_state == ANET_CHAT_LINK_MODEL_REFUSED);
}

using anet_chat_host::ObservedEvent;

// The screen hears the model's state, each reply's text as the host gets it and its figures,
// and each new conversation; it changes nothing the host is sent (specs/0121, SCR-2, SCR-3).
void TheScreenHearsWhatTheHostIsSentAndChangesNothing() {
  MemoryBoardOptions quiet_options;
  quiet_options.observe = false;
  Session quiet{quiet_options};
  StoreSigned(&quiet, Model(), kSiteSeed);
  quiet.Start();
  bool quiet_in_order = false;
  const Reply quiet_reply =
      DecodeReply(quiet.Send(ANET_MICRO_LINK_CHAT, Text("Hello!")), &quiet_in_order);
  CHAT_CHECK(quiet_in_order && quiet_reply.recorded);

  Session session{MemoryBoardOptions{}};
  StoreSigned(&session, Model(), kSiteSeed);
  session.Start();
  CHAT_CHECK(session.board.observed.size() == 1);
  CHAT_CHECK(session.board.observed[0].kind == ANET_CHAT_LINK_EVENT_MODEL);
  CHAT_CHECK(session.board.observed[0].model_state == ANET_CHAT_LINK_MODEL_SERVED);
  CHAT_CHECK(session.board.observed[0].context_size == 512);
  session.board.observed.clear();

  bool in_order = false;
  const Reply reply = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text("Hello!")), &in_order);
  CHAT_CHECK(in_order && reply.recorded);
  CHAT_CHECK(reply.text == quiet_reply.text);
  CHAT_CHECK(reply.history_fnv1a == quiet_reply.history_fnv1a);
  const std::vector<ObservedEvent>& events = session.board.observed;
  CHAT_CHECK(events.size() >= 3);
  CHAT_CHECK(events.front().kind == ANET_CHAT_LINK_EVENT_READING);
  CHAT_CHECK(events.back().kind == ANET_CHAT_LINK_EVENT_REPLY_END);
  std::string heard;
  for (size_t index = 1; index + 1 < events.size(); ++index) {
    CHAT_CHECK(events[index].kind == ANET_CHAT_LINK_EVENT_TEXT);
    heard += events[index].text;
  }
  CHAT_CHECK(heard == reply.text);
  CHAT_CHECK(events.back().tokens_per_second_times_1000 == reply.tokens_per_second_times_1000);
  CHAT_CHECK(events.back().context_used == reply.context_used);
  CHAT_CHECK(events.back().context_size == reply.context_size);
  session.board.observed.clear();

  const std::vector<SentFrame> reset = session.Send(ANET_MICRO_LINK_CHAT_RESET, {});
  CHAT_CHECK(reset.size() == 1 && reset[0].payload.size() == 4);
  uint32_t reset_context = 0;
  std::memcpy(&reset_context, reset[0].payload.data(), sizeof(reset_context));
  CHAT_CHECK(session.board.observed.size() == 1);
  CHAT_CHECK(session.board.observed[0].kind == ANET_CHAT_LINK_EVENT_RESET);
  CHAT_CHECK(session.board.observed[0].context_used == reset_context);
  session.board.observed.clear();

  // An upload is heard as it begins and as the new model is served, once each.
  const Signed made = SignWith(kSiteSeed, Model());
  session.Upload(Model(), made.signature);
  CHAT_CHECK(session.board.observed.size() == 2);
  CHAT_CHECK(session.board.observed[0].model_state == ANET_CHAT_LINK_MODEL_UPLOADING);
  CHAT_CHECK(session.board.observed[0].reason == "an upload is in progress");
  CHAT_CHECK(session.board.observed[1].model_state == ANET_CHAT_LINK_MODEL_SERVED);
}

// The information record says whether a screen is built in and how it fares (SCR-4, SCR-5).
void TheInformationRecordCarriesTheScreenState() {
  Session plain{MemoryBoardOptions{}};
  plain.Start();
  const Info none = AskInfo(&plain);
  CHAT_CHECK(none.model_state == ANET_CHAT_LINK_MODEL_NONE);
  CHAT_CHECK(none.screen == ANET_CHAT_LINK_SCREEN_NONE);
  CHAT_CHECK(none.text_mode == ANET_CHAT_LINK_TEXT_NONE);
  CHAT_CHECK(plain.board.observed.size() == 1);
  CHAT_CHECK(plain.board.observed[0].model_state == ANET_CHAT_LINK_MODEL_NONE);
  CHAT_CHECK(plain.board.observed[0].reason == "no chat model has been uploaded");
  for (const uint8_t state : {ANET_CHAT_LINK_SCREEN_WORKING, ANET_CHAT_LINK_SCREEN_ABSENT,
                              ANET_CHAT_LINK_SCREEN_FAILED}) {
    MemoryBoardOptions options;
    options.screen_state = state;
    Session session{options};
    session.Start();
    CHAT_CHECK(AskInfo(&session).screen == state);
  }
}

// Writing alone needs a served model that completes text and a sensible opening (ALN-4).
void OnlyAServedStoryModelWritesAlone() {
  anet_chat_link_alone_story story{};
  Session empty{MemoryBoardOptions{}};
  empty.Start();
  CHAT_CHECK(anet_chat_link_write_alone(empty.link, "Once", 4, NeverInterrupted, nullptr, &story) ==
             ANET_CHAT_LINK_ALONE_NOT_SERVED);
  Session chat{MemoryBoardOptions{}};
  StoreSigned(&chat, Model(), kSiteSeed);
  chat.Start();
  CHAT_CHECK(anet_chat_link_write_alone(chat.link, "Once", 4, NeverInterrupted, nullptr, &story) ==
             ANET_CHAT_LINK_ALONE_NOT_COMPLETION);
  CHAT_CHECK(chat.board.TakeSent().empty());
}

// Each opening's story written alone is the host's, token for token, and nothing is sent; the
// screen hears it as it hears a host's reply (ALN-2).
void StoriesWrittenAloneAreTheHostsStories() {
  CHAT_CHECK(!story_openings.empty());
  Session alone{MemoryBoardOptions{}};
  StoreSigned(&alone, loaded_story_model, kSiteSeed);
  alone.Start();
  Session host{MemoryBoardOptions{}};
  StoreSigned(&host, loaded_story_model, kSiteSeed);
  host.Start();
  alone.board.TakeSent();
  host.board.TakeSent();
  for (const std::string& opening : story_openings) {
    alone.board.observed.clear();
    anet_chat_link_alone_story story{};
    CHAT_CHECK(anet_chat_link_write_alone(alone.link, opening.data(), opening.size(),
                                          NeverInterrupted, nullptr, &story) ==
               ANET_CHAT_LINK_ALONE_WRITTEN);
    CHAT_CHECK(alone.board.TakeSent().empty());
    bool in_order = false;
    const Reply reply = DecodeReply(host.Send(ANET_MICRO_LINK_CHAT, Text(opening)), &in_order);
    CHAT_CHECK(in_order && reply.recorded);
    CHAT_CHECK(story.history_fnv1a == reply.history_fnv1a);
    CHAT_CHECK(story.new_tokens > 0);
    const std::vector<ObservedEvent>& events = alone.board.observed;
    CHAT_CHECK(events.size() >= 3);
    CHAT_CHECK(events.front().kind == ANET_CHAT_LINK_EVENT_READING);
    CHAT_CHECK(events.front().text == opening);
    CHAT_CHECK(events.back().kind == ANET_CHAT_LINK_EVENT_REPLY_END);
    std::string heard;
    for (size_t index = 1; index + 1 < events.size(); ++index) {
      CHAT_CHECK(events[index].kind == ANET_CHAT_LINK_EVENT_TEXT);
      heard += events[index].text;
    }
    CHAT_CHECK(heard == reply.text);
  }
  CHAT_CHECK(alone.board.watch_begins == alone.board.watch_ends);
  CHAT_CHECK(alone.board.watch_steps > 0);
}

// A host that starts talking stops the story after the step in progress (ALN-3), and an empty
// opening is refused (ALN-4).
void TheHostInterruptsAStoryWrittenAlone() {
  Session session{MemoryBoardOptions{}};
  StoreSigned(&session, loaded_story_model, kSiteSeed);
  session.Start();
  anet_chat_link_alone_story story{};
  CHAT_CHECK(anet_chat_link_write_alone(session.link, "", 0, NeverInterrupted, nullptr, &story) ==
             ANET_CHAT_LINK_ALONE_BAD_REQUEST);
  const std::string opening = story_openings.front();
  CHAT_CHECK(anet_chat_link_write_alone(session.link, opening.data(), opening.size(),
                                        AlwaysInterrupted, nullptr, &story) ==
             ANET_CHAT_LINK_ALONE_WRITTEN);
  CHAT_CHECK(story.end == ANET_CHAT_LINK_END_STOP_REQUEST);
  CHAT_CHECK(story.new_tokens <= 1);
  bool in_order = false;
  const Reply reply = DecodeReply(session.Send(ANET_MICRO_LINK_CHAT, Text(opening)), &in_order);
  CHAT_CHECK(in_order && reply.recorded && !reply.text.empty());
}

struct TestCase {
  const char* name;
  void (*run)();
};

const TestCase kTests[] = {
    {"a signed model is served and replies stream with a record",
     ASignedModelIsServedAndRepliesStreamWithARecord},
    {"unsigned, changed or foreign models are refused", UnsignedChangedOrForeignModelsAreRefused},
    {"bad requests are refused", BadRequestsAreRefused},
    {"a stop request and the token limit end a reply", AStopRequestAndTheTokenLimitEndAReply},
    {"a reset starts a new conversation", AResetStartsANewConversation},
    {"uploads replace the model and a stopped upload serves nothing",
     UploadsReplaceTheModelAndAStoppedUploadServesNothing},
    {"a failed state write serves nothing after restart",
     AFailedStateWriteServesNothingAfterRestart},
    {"a decision model is neither served nor taken", ADecisionModelIsNeitherServedNorTaken},
    {"the screen hears what the host is sent and changes nothing",
     TheScreenHearsWhatTheHostIsSentAndChangesNothing},
    {"the information record carries the screen state",
     TheInformationRecordCarriesTheScreenState},
    {"only a served story model writes alone", OnlyAServedStoryModelWritesAlone},
};

const TestCase kStoryTests[] = {
    {"stories written alone are the host's stories", StoriesWrittenAloneAreTheHostsStories},
    {"the host interrupts a story written alone", TheHostInterruptsAStoryWrittenAlone},
};

std::vector<std::string> ReadLines(const char* path) {
  std::ifstream file(path);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

void RunAll(const TestCase* tests, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    const int before = failures;
    tests[index].run();
    std::printf("%s %s\n", failures == before ? "ok  " : "FAIL", tests[index].name);
  }
}

}  // namespace

const std::vector<uint8_t>& Model() { return loaded_model; }

}  // namespace anet_chat_test

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) {
    std::fprintf(stderr,
                 "usage: anet_chat_tests <model file> [<story model file> <story openings file>]\n");
    return 2;
  }
  anet_chat_test::loaded_model = anet_chat_host::ReadFile(argv[1]);
  anet_chat_test::RunAll(anet_chat_test::kTests, std::size(anet_chat_test::kTests));
  if (argc == 4) {
    anet_chat_test::loaded_story_model = anet_chat_host::ReadFile(argv[2]);
    anet_chat_test::story_openings = anet_chat_test::ReadLines(argv[3]);
    if (anet_chat_test::story_openings.empty()) {
      std::fprintf(stderr, "%s holds no story openings\n", argv[3]);
      return 2;
    }
    anet_chat_test::RunAll(anet_chat_test::kStoryTests, std::size(anet_chat_test::kStoryTests));
  }
  std::printf("%d failure(s)\n", anet_chat_test::failures);
  return anet_chat_test::failures == 0 ? 0 : 1;
}
