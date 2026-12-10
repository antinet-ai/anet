// The serial link (specs/0112, ES3-6 to ES3-9): frames, signed uploads into two slots, rollback,
// restarts and refusals, run against the in-memory board of link_platform.h.
#include <cstring>

#include "check.h"
#include "fixtures.h"
#include "link/frames.h"
#include "link/service.h"
#include "link_platform.h"
#include "test_list.h"
#include "trees/tree_fixtures.h"

namespace anet_micro_test {
namespace {

ANET_MICRO_LARGE_BUFFER alignas(16) uint8_t service_storage[200 * 1024];
ANET_MICRO_LARGE_BUFFER uint8_t request[ANET_MICRO_LINK_MAX_FRAME];
ANET_MICRO_LARGE_BUFFER uint8_t answer[ANET_MICRO_LINK_MAX_FRAME];
ANET_MICRO_LARGE_BUFFER uint8_t request_payload[ANET_MICRO_LINK_MAX_PAYLOAD];

struct Link {
  LinkBoard board;
  anet_micro_device_service* service;
  uint32_t sequence;
};

struct Reply {
  uint8_t type;
  uint32_t sequence;
  uint32_t size;
  const uint8_t* payload;
};

uint32_t U32At(const uint8_t* bytes) {
  return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}

void PutU32(uint8_t* bytes, uint32_t value) {
  for (int index = 0; index < 4; ++index) {
    bytes[index] = static_cast<uint8_t>(value >> (8 * index));
  }
}

bool Start(Link* link) {
  link->service = anet_micro_device_service_start(service_storage, &link->board.platform);
  link->sequence = 0;
  return link->service != nullptr && anet_micro_device_service_size() <= sizeof(service_storage);
}

// Sends raw bytes and parses the one answer they produce.
bool SendBytes(Link* link, const uint8_t* bytes, size_t size, Reply* reply) {
  size_t consumed = 0;
  size_t answer_size = 0;
  anet_micro_device_service_feed(link->service, bytes, size, &consumed, answer, sizeof(answer),
                                 &answer_size);
  if (answer_size == 0) {
    return false;
  }
  anet_micro_link_parser parser;
  static uint8_t parse_buffer[ANET_MICRO_LINK_MAX_FRAME];
  anet_micro_link_parser_init(&parser, parse_buffer);
  anet_micro_link_frame frame;
  size_t used = 0;
  if (anet_micro_link_parse(&parser, answer, answer_size, &used, &frame) !=
      ANET_MICRO_LINK_PARSE_FRAME) {
    return false;
  }
  *reply = {frame.type, frame.sequence, frame.payload_size, frame.payload};
  return true;
}

bool Request(Link* link, uint8_t type, const uint8_t* payload, size_t size, Reply* reply) {
  const size_t frame_size = anet_micro_link_encode(type, ++link->sequence, payload, size, request,
                                                   sizeof(request));
  return frame_size > 0 && SendBytes(link, request, frame_size, reply);
}

// A record's first bytes name the target and kernels (u8 length + bytes each); returns what
// follows them.
const uint8_t* AfterOrigin(const uint8_t* record) {
  const uint8_t* at = record;
  at += 1 + at[0];
  at += 1 + at[0];
  return at;
}

uint16_t ErrorCode(const Reply& reply) {
  return reply.type == ANET_MICRO_LINK_ERROR
             ? static_cast<uint16_t>(reply.payload[0] | (reply.payload[1] << 8))
             : 0;
}

// Uploads model as `kind`, signed with the fixture key unless `signature` is given.
bool Upload(Link* link, const uint8_t* model, size_t size, uint8_t kind, Reply* reply,
            const uint8_t* signature = nullptr) {
  uint8_t begin[72] = {};
  begin[0] = kind;
  PutU32(begin + 4, static_cast<uint32_t>(size));
  if (signature != nullptr) {
    std::memcpy(begin + 8, signature, 64);
  } else {
    SignWithFixtureKey(model, size, begin + 8);
  }
  if (!Request(link, ANET_MICRO_LINK_PUT_BEGIN, begin, sizeof(begin), reply) ||
      reply->type != anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_BEGIN)) {
    return false;
  }
  constexpr size_t kChunk = 8 * 1024;
  for (size_t offset = 0; offset < size; offset += kChunk) {
    const size_t count = size - offset < kChunk ? size - offset : kChunk;
    PutU32(request_payload, static_cast<uint32_t>(offset));
    std::memcpy(request_payload + 4, model + offset, count);
    if (!Request(link, ANET_MICRO_LINK_PUT_CHUNK, request_payload, count + 4, reply) ||
        reply->type != anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_CHUNK)) {
      return false;
    }
  }
  return Request(link, ANET_MICRO_LINK_PUT_END, nullptr, 0, reply);
}

const TreeFixture& FirstFloatTree() {
  for (size_t index = 0; index < kTreeFixtureCount; ++index) {
    if (kTreeFixtures[index].precision_bits == 32) {
      return kTreeFixtures[index];
    }
  }
  return kTreeFixtures[0];
}

// Asks for one row of the 32-bit tree fixture and checks the answer's outputs and sums.
bool TreeAnswersRowZero(Link* link) {
  const TreeFixture& fixture = FirstFloatTree();
  for (uint32_t feature = 0; feature < fixture.feature_count; ++feature) {
    PutU32(request_payload + 4 * feature, static_cast<uint32_t>(fixture.input[feature]));
  }
  Reply reply;
  if (!Request(link, ANET_MICRO_LINK_INFER, request_payload, 4 * fixture.feature_count, &reply) ||
      reply.type != anet_micro_link_answer_type(ANET_MICRO_LINK_INFER)) {
    return false;
  }
  // Answer record: origin, digest (32), slot, precision, time (4), count (4), then two outputs.
  const uint8_t* at = AfterOrigin(reply.payload) + 32 + 2 + 4;
  if (U32At(at) != 2) {
    return false;
  }
  at += 4;
  for (int part = 0; part < 2; ++part) {
    const uint64_t* expected = part == 0 ? fixture.output : fixture.raw;
    const uint32_t size = U32At(at + 1);
    at += 5;
    for (uint32_t index = 0; index < size / 4; ++index) {
      if (U32At(at + 4 * index) != static_cast<uint32_t>(expected[index])) {
        return false;
      }
    }
    at += size;
  }
  return true;
}

}  // namespace

void FramesRoundTripAndRefuseDamage() {
  const uint8_t payload[5] = {1, 2, 3, 4, 5};
  const size_t size = anet_micro_link_encode(ANET_MICRO_LINK_INFO, 7, payload, 5, request,
                                             sizeof(request));
  ANET_CHECK(size == ANET_MICRO_LINK_HEADER_BYTES + 5 + ANET_MICRO_LINK_CRC_BYTES);
  static uint8_t buffer[ANET_MICRO_LINK_MAX_FRAME];
  anet_micro_link_parser parser;
  anet_micro_link_parser_init(&parser, buffer);
  anet_micro_link_frame frame;
  size_t used = 0;
  // Noise before a frame is skipped one byte at a time, without a frame.
  const uint8_t noise[3] = {0x00, 0xA5, 0x00};
  ANET_CHECK(anet_micro_link_parse(&parser, noise, 3, &used, &frame) ==
             ANET_MICRO_LINK_PARSE_BAD_MAGIC);
  ANET_CHECK(anet_micro_link_parse(&parser, request, size, &used, &frame) ==
             ANET_MICRO_LINK_PARSE_FRAME);
  ANET_CHECK(frame.type == ANET_MICRO_LINK_INFO && frame.sequence == 7 && frame.payload_size == 5);
  ANET_CHECK(std::memcmp(frame.payload, payload, 5) == 0);
  request[size - 1] ^= 1;
  ANET_CHECK(anet_micro_link_parse(&parser, request, size, &used, &frame) ==
             ANET_MICRO_LINK_PARSE_BAD_CRC);
  request[size - 1] ^= 1;
  request[3] = 1;
  ANET_CHECK(anet_micro_link_parse(&parser, request, size, &used, &frame) ==
             ANET_MICRO_LINK_PARSE_BAD_RESERVED);
  request[3] = 0;
  PutU32(request + 8, ANET_MICRO_LINK_MAX_PAYLOAD + 1);
  ANET_CHECK(anet_micro_link_parse(&parser, request, ANET_MICRO_LINK_HEADER_BYTES, &used,
                                   &frame) == ANET_MICRO_LINK_PARSE_TOO_LONG);
}

void AFreshBoardServesNoModel() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  Reply reply;
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_INFER, request_payload, 4, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_NO_MODEL);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_ROLLBACK, nullptr, 0, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_NO_MODEL);
}

void ASignedTreeUploadAnswersAsAnetTrees() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_END));
  const uint8_t* record = AfterOrigin(reply.payload);
  ANET_CHECK(reply.payload[0] == 4 && std::memcmp(reply.payload + 1, "test", 4) == 0);
  ANET_CHECK(record[0] == 0 && record[1] == ANET_MICRO_MODEL_TREES);
  ANET_CHECK(TreeAnswersRowZero(&link));
  ANET_CHECK(link.board.watch_begins == 1 && link.board.watch_ends == 1);
}

void AnUnsignedOrChangedUploadIsRefusedAndTheModelStays() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  uint8_t wrong_signature[64];
  SignWithFixtureKey(LoadCheckModel(), LoadCheckModelSize(), wrong_signature);
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply,
                    wrong_signature));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_SIGNATURE);
  ANET_CHECK(TreeAnswersRowZero(&link));
}

void UploadsSwitchSlotsAndRollBack() {
  Link link;
  ResetLinkBoard(&link.board, 16 * 1024);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  ANET_CHECK(Upload(&link, LoadCheckModel(), LoadCheckModelSize(),
                    ANET_MICRO_MODEL_RUNTIME, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_END));
  // The person model is in slot 1 and, with 16 KiB of internal arena, in the external one.
  ANET_CHECK(AfterOrigin(reply.payload)[0] == 1 && AfterOrigin(reply.payload)[3] == 1);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_ROLLBACK, nullptr, 0, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_ROLLBACK));
  ANET_CHECK(AfterOrigin(reply.payload)[0] == 0);
  ANET_CHECK(TreeAnswersRowZero(&link));
  // A damaged earlier model is refused on rollback, and the current one keeps answering.
  LinkSlotBytes(1)[1000] ^= 1;
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_ROLLBACK, nullptr, 0, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_SIGNATURE);
  ANET_CHECK(TreeAnswersRowZero(&link));
}

void ARestartServesTheActiveSlotOnlyIfItVerifies() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  ANET_CHECK(Start(&link));
  ANET_CHECK(TreeAnswersRowZero(&link));
  LinkSlotBytes(0)[64] ^= 1;
  ANET_CHECK(Start(&link));
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_INFER, request_payload, 4, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_NO_MODEL);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_INFO, nullptr, 0, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_INFO));
}

void BadFramesAndSequencesChangeNothing() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  const uint32_t accepted = link.sequence;
  // A request out of sequence is refused and names the sequence the device expects.
  size_t size = anet_micro_link_encode(ANET_MICRO_LINK_ROLLBACK, accepted + 5, nullptr, 0, request,
                                       sizeof(request));
  ANET_CHECK(SendBytes(&link, request, size, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_SEQUENCE);
  ANET_CHECK(U32At(reply.payload + 2) == accepted + 1);
  // A frame with a bad CRC is refused as a frame.
  size = anet_micro_link_encode(ANET_MICRO_LINK_ROLLBACK, accepted + 1, nullptr, 0, request,
                                sizeof(request));
  request[size - 2] ^= 0x40;
  ANET_CHECK(SendBytes(&link, request, size, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_FRAME);
  // A chunk with no upload, and an unknown request, are refused.
  PutU32(request_payload, 0);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_PUT_CHUNK, request_payload, 8, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_NO_UPLOAD);
  ANET_CHECK(Request(&link, 0x33, nullptr, 0, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST);
  --link.sequence;
  ANET_CHECK(TreeAnswersRowZero(&link));
}

void AFailedStateWriteKeepsTheEarlierModel() {
  Link link;
  ResetLinkBoard(&link.board, kArenaBytes);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  link.board.fail_next_state_write = 1;
  ANET_CHECK(Upload(&link, LoadCheckModel(), LoadCheckModelSize(),
                    ANET_MICRO_MODEL_RUNTIME, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_STORAGE);
  ANET_CHECK(TreeAnswersRowZero(&link));
}

// specs/0144 LCF-28: while the active slot's model does not load, an upload is written over it,
// so one cut off leaves the earlier verified model in the other slot to roll back to.
void ACutOffUploadKeepsTheEarlierModelWhileNoneIsServed() {
  Link link;
  ResetLinkBoard(&link.board, 16 * 1024);
  ANET_CHECK(Start(&link));
  const TreeFixture& fixture = FirstFloatTree();
  Reply reply;
  ANET_CHECK(Upload(&link, fixture.file, *fixture.file_size, ANET_MICRO_MODEL_TREES, &reply));
  ANET_CHECK(Upload(&link, LoadCheckModel(), LoadCheckModelSize(),
                    ANET_MICRO_MODEL_RUNTIME, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_END));
  LinkSlotBytes(1)[1000] ^= 1;
  ANET_CHECK(Start(&link));
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_INFER, request_payload, 4, &reply));
  ANET_CHECK(ErrorCode(reply) == ANET_MICRO_LINK_ERROR_NO_MODEL);

  uint8_t begin[72] = {};
  begin[0] = ANET_MICRO_MODEL_TREES;
  PutU32(begin + 4, static_cast<uint32_t>(*fixture.file_size));
  SignWithFixtureKey(fixture.file, *fixture.file_size, begin + 8);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_PUT_BEGIN, begin, sizeof(begin), &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_BEGIN));
  ANET_CHECK(reply.payload[0] == 1);
  PutU32(request_payload, 0);
  std::memcpy(request_payload + 4, fixture.file, 8);
  ANET_CHECK(Request(&link, ANET_MICRO_LINK_PUT_CHUNK, request_payload, 12, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_CHUNK));

  ANET_CHECK(Request(&link, ANET_MICRO_LINK_ROLLBACK, nullptr, 0, &reply));
  ANET_CHECK(reply.type == anet_micro_link_answer_type(ANET_MICRO_LINK_ROLLBACK));
  ANET_CHECK(AfterOrigin(reply.payload)[0] == 0);
  ANET_CHECK(TreeAnswersRowZero(&link));
}

}  // namespace anet_micro_test
