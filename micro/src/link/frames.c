#include "frames.h"

#include <string.h>

static const uint8_t kMagic0 = 0xA5;
static const uint8_t kMagic1 = 0x4E;

static uint32_t ReadU32(const uint8_t* bytes) {
  return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16) |
         ((uint32_t)bytes[3] << 24);
}

static void WriteU32(uint8_t* bytes, uint32_t value) {
  bytes[0] = (uint8_t)value;
  bytes[1] = (uint8_t)(value >> 8);
  bytes[2] = (uint8_t)(value >> 16);
  bytes[3] = (uint8_t)(value >> 24);
}

uint32_t anet_micro_link_crc32(const uint8_t* data, size_t size) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t index = 0; index < size; ++index) {
    crc ^= data[index];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

void anet_micro_link_parser_init(anet_micro_link_parser* parser, uint8_t* buffer) {
  parser->buffer = buffer;
  parser->filled = 0;
}

anet_micro_link_parse_status anet_micro_link_parse(anet_micro_link_parser* parser,
                                                   const uint8_t* data, size_t size,
                                                   size_t* consumed, anet_micro_link_frame* frame) {
  size_t used = 0;
  while (used < size) {
    const uint8_t byte = data[used++];
    // The first two bytes must be the magic; anything else is dropped here, one byte at a time.
    if (parser->filled == 0 && byte != kMagic0) {
      *consumed = used;
      return ANET_MICRO_LINK_PARSE_BAD_MAGIC;
    }
    if (parser->filled == 1 && byte != kMagic1) {
      parser->filled = 0;
      *consumed = used;
      return ANET_MICRO_LINK_PARSE_BAD_MAGIC;
    }
    parser->buffer[parser->filled++] = byte;
    if (parser->filled == ANET_MICRO_LINK_HEADER_BYTES) {
      if (parser->buffer[3] != 0) {
        parser->filled = 0;
        *consumed = used;
        return ANET_MICRO_LINK_PARSE_BAD_RESERVED;
      }
      if (ReadU32(parser->buffer + 8) > ANET_MICRO_LINK_MAX_PAYLOAD) {
        parser->filled = 0;
        *consumed = used;
        return ANET_MICRO_LINK_PARSE_TOO_LONG;
      }
    }
    if (parser->filled < ANET_MICRO_LINK_HEADER_BYTES) {
      continue;
    }
    const uint32_t payload_size = ReadU32(parser->buffer + 8);
    const size_t frame_size =
        ANET_MICRO_LINK_HEADER_BYTES + (size_t)payload_size + ANET_MICRO_LINK_CRC_BYTES;
    if (parser->filled < frame_size) {
      continue;
    }
    parser->filled = 0;
    *consumed = used;
    const size_t covered = frame_size - ANET_MICRO_LINK_CRC_BYTES;
    if (anet_micro_link_crc32(parser->buffer, covered) != ReadU32(parser->buffer + covered)) {
      return ANET_MICRO_LINK_PARSE_BAD_CRC;
    }
    frame->type = parser->buffer[2];
    frame->sequence = ReadU32(parser->buffer + 4);
    frame->payload_size = payload_size;
    frame->payload = parser->buffer + ANET_MICRO_LINK_HEADER_BYTES;
    return ANET_MICRO_LINK_PARSE_FRAME;
  }
  *consumed = used;
  return ANET_MICRO_LINK_PARSE_PENDING;
}

size_t anet_micro_link_encode(uint8_t type, uint32_t sequence, const uint8_t* payload,
                              size_t payload_size, uint8_t* out, size_t out_capacity) {
  if (payload_size > ANET_MICRO_LINK_MAX_PAYLOAD ||
      out_capacity < ANET_MICRO_LINK_HEADER_BYTES + payload_size + ANET_MICRO_LINK_CRC_BYTES ||
      (payload_size > 0 && payload == NULL)) {
    return 0;
  }
  out[0] = kMagic0;
  out[1] = kMagic1;
  out[2] = type;
  out[3] = 0;
  WriteU32(out + 4, sequence);
  WriteU32(out + 8, (uint32_t)payload_size);
  if (payload_size > 0) {
    memmove(out + ANET_MICRO_LINK_HEADER_BYTES, payload, payload_size);
  }
  const size_t covered = ANET_MICRO_LINK_HEADER_BYTES + payload_size;
  WriteU32(out + covered, anet_micro_link_crc32(out, covered));
  return covered + ANET_MICRO_LINK_CRC_BYTES;
}

const char* anet_micro_link_parse_status_name(anet_micro_link_parse_status status) {
  switch (status) {
    case ANET_MICRO_LINK_PARSE_PENDING: return "the frame is not complete";
    case ANET_MICRO_LINK_PARSE_FRAME: return "a frame";
    case ANET_MICRO_LINK_PARSE_BAD_MAGIC: return "a byte outside a frame";
    case ANET_MICRO_LINK_PARSE_BAD_RESERVED: return "a frame's reserved byte is not zero";
    case ANET_MICRO_LINK_PARSE_TOO_LONG: return "a frame's payload is longer than the limit";
    case ANET_MICRO_LINK_PARSE_BAD_CRC: return "a frame's CRC does not match";
  }
  return "unknown parse status";
}
