// The frames a device and its host exchange over a serial link (specs/0112, ES3-8 and ES3-13).
//
//   offset 0   magic 0xA5 0x4E
//          2   type (u8): a request type, the same type with 0x80 set for its answer, or 0x7F
//              for an error
//          3   zero
//          4   sequence (u32): each request's is one more than the last one the device accepted;
//              an answer repeats its request's
//          8   payload length (u32), at most ANET_MICRO_LINK_MAX_PAYLOAD
//         12   payload
//   12 + length  CRC-32 (IEEE) of every byte before it
//
// All numbers are little-endian. The parser takes bytes as they arrive and never reads past the
// frame it holds.
#ifndef ANET_MICRO_LINK_FRAMES_H_
#define ANET_MICRO_LINK_FRAMES_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_MICRO_LINK_HEADER_BYTES 12
#define ANET_MICRO_LINK_CRC_BYTES 4
// A board short of RAM builds with a smaller payload. The host reads the board's largest chunk
// from its information record and uploads in chunks no larger (specs/0133 BDG-7), so a payload
// holds at least a 4 KiB chunk and its four-byte offset.
#ifndef ANET_MICRO_LINK_MAX_PAYLOAD
#define ANET_MICRO_LINK_MAX_PAYLOAD (36 * 1024)
#endif
typedef char anet_micro_link_payload_holds_a_chunk[(ANET_MICRO_LINK_MAX_PAYLOAD >= 4 * 1024 + 4) ? 1 : -1];
#define ANET_MICRO_LINK_MAX_FRAME \
  (ANET_MICRO_LINK_HEADER_BYTES + ANET_MICRO_LINK_MAX_PAYLOAD + ANET_MICRO_LINK_CRC_BYTES)
#define ANET_MICRO_LINK_ANSWER_BIT 0x80

typedef enum anet_micro_link_type {
  ANET_MICRO_LINK_INFO = 0x01,
  ANET_MICRO_LINK_PUT_BEGIN = 0x02,
  ANET_MICRO_LINK_PUT_CHUNK = 0x03,
  ANET_MICRO_LINK_PUT_END = 0x04,
  ANET_MICRO_LINK_INFER = 0x05,
  ANET_MICRO_LINK_ROLLBACK = 0x06,
  // The chat firmware's requests (specs/0113, ES3C-5).
  ANET_MICRO_LINK_CHAT = 0x07,
  ANET_MICRO_LINK_CHAT_RESET = 0x08,
  ANET_MICRO_LINK_ERROR = 0x7F
} anet_micro_link_type;

// The type of the answer to a request of `request_type`.
static inline uint8_t anet_micro_link_answer_type(uint8_t request_type) {
  return (uint8_t)(request_type | ANET_MICRO_LINK_ANSWER_BIT);
}

typedef enum anet_micro_link_parse_status {
  // More bytes are needed before a frame is complete.
  ANET_MICRO_LINK_PARSE_PENDING = 0,
  ANET_MICRO_LINK_PARSE_FRAME = 1,
  ANET_MICRO_LINK_PARSE_BAD_MAGIC = 2,
  ANET_MICRO_LINK_PARSE_BAD_RESERVED = 3,
  ANET_MICRO_LINK_PARSE_TOO_LONG = 4,
  ANET_MICRO_LINK_PARSE_BAD_CRC = 5
} anet_micro_link_parse_status;

typedef struct anet_micro_link_frame {
  uint8_t type;
  uint32_t sequence;
  uint32_t payload_size;
  const uint8_t* payload;
} anet_micro_link_frame;

// Holds the bytes of one frame while it arrives. buffer must hold ANET_MICRO_LINK_MAX_FRAME bytes.
typedef struct anet_micro_link_parser {
  uint8_t* buffer;
  size_t filled;
} anet_micro_link_parser;

void anet_micro_link_parser_init(anet_micro_link_parser* parser, uint8_t* buffer);

// Takes bytes from data until a frame is complete or refused, and reports how many it consumed.
// On ANET_MICRO_LINK_PARSE_FRAME, frame points into the parser's buffer until the next call. On a
// refusal the parser discards what it held and starts over at the next byte, so a stream with
// noise in it resynchronises on the next magic.
anet_micro_link_parse_status anet_micro_link_parse(anet_micro_link_parser* parser,
                                                   const uint8_t* data, size_t size,
                                                   size_t* consumed, anet_micro_link_frame* frame);

// Writes a frame into out, which must hold its header, payload and CRC. Returns the frame's size,
// or 0 when the payload is too long or out is too small.
size_t anet_micro_link_encode(uint8_t type, uint32_t sequence, const uint8_t* payload,
                              size_t payload_size, uint8_t* out, size_t out_capacity);

uint32_t anet_micro_link_crc32(const uint8_t* data, size_t size);

const char* anet_micro_link_parse_status_name(anet_micro_link_parse_status status);

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_LINK_FRAMES_H_
