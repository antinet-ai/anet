// Little-endian reading and writing of the link's payloads (specs/0112, ES3-8). A reader never
// reads past its end and a writer never writes past its capacity; either remembers that it ran
// out, so a handler checks once at the end.
#ifndef ANET_MICRO_LINK_BYTES_H_
#define ANET_MICRO_LINK_BYTES_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace anet_micro_link {

class ByteReader {
 public:
  ByteReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  uint8_t U8() {
    uint8_t value = 0;
    Take(&value, 1);
    return value;
  }
  uint32_t U32() {
    uint8_t bytes[4] = {0, 0, 0, 0};
    Take(bytes, 4);
    return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
  }
  void Bytes(uint8_t* out, size_t count) { Take(out, count); }
  const uint8_t* Rest(size_t* count) {
    *count = size_ - offset_;
    const uint8_t* rest = data_ + offset_;
    offset_ = size_;
    return rest;
  }
  bool Failed() const { return failed_; }
  bool AtEnd() const { return offset_ == size_; }

 private:
  void Take(uint8_t* out, size_t count) {
    if (failed_ || count > size_ - offset_) {
      failed_ = true;
      std::memset(out, 0, count);
      return;
    }
    std::memcpy(out, data_ + offset_, count);
    offset_ += count;
  }

  const uint8_t* data_;
  size_t size_;
  size_t offset_ = 0;
  bool failed_ = false;
};

class ByteWriter {
 public:
  ByteWriter(uint8_t* data, size_t capacity) : data_(data), capacity_(capacity) {}

  void U8(uint8_t value) { Put(&value, 1); }
  void U16(uint16_t value) {
    const uint8_t bytes[2] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8)};
    Put(bytes, 2);
  }
  void U32(uint32_t value) {
    const uint8_t bytes[4] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8),
                              static_cast<uint8_t>(value >> 16), static_cast<uint8_t>(value >> 24)};
    Put(bytes, 4);
  }
  void Bytes(const uint8_t* bytes, size_t count) { Put(bytes, count); }
  // A short name: its length (at most 255 bytes) and its bytes.
  void Name(const char* name) {
    const size_t length = name == nullptr ? 0 : std::strlen(name);
    const size_t kept = length > 255 ? 255 : length;
    U8(static_cast<uint8_t>(kept));
    Put(reinterpret_cast<const uint8_t*>(name), kept);
  }
  // Space for `count` bytes the caller fills, or null when they do not fit.
  uint8_t* Reserve(size_t count) {
    if (failed_ || count > capacity_ - size_) {
      failed_ = true;
      return nullptr;
    }
    uint8_t* reserved = data_ + size_;
    size_ += count;
    return reserved;
  }
  size_t Size() const { return size_; }
  bool Failed() const { return failed_; }

 private:
  void Put(const uint8_t* bytes, size_t count) {
    if (failed_ || count > capacity_ - size_) {
      failed_ = true;
      return;
    }
    if (count > 0) {
      std::memcpy(data_ + size_, bytes, count);
    }
    size_ += count;
  }

  uint8_t* data_;
  size_t capacity_;
  size_t size_ = 0;
  bool failed_ = false;
};

}  // namespace anet_micro_link

#endif  // ANET_MICRO_LINK_BYTES_H_
