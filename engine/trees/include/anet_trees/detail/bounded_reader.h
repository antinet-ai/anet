/*!
 * \file bounded_reader.h
 * \brief Deserializer mix-in over an in-memory model file that never reads past its end.
 *
 * The stream reader this library shipped with checks neither the stream's state nor the lengths
 * it reads, so a short or crafted file made it allocate whatever a length field said and loop
 * over trees that were never there (specs/0081 TRE-4). Every length here is checked against the
 * bytes that remain before anything is allocated, and bool fields are checked to hold 0 or 1.
 */
#ifndef ANET_TREES_DETAIL_BOUNDED_READER_H_
#define ANET_TREES_DETAIL_BOUNDED_READER_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

#include <anet_trees/contiguous_array.h>
#include <anet_trees/error.h>

namespace anet_trees::detail::serializer {

class BoundedReaderMixIn {
 public:
  BoundedReaderMixIn(char const* data, std::size_t size) : data_(data), remaining_(size) {}

  template <typename T>
  void DeserializeScalar(T* field) {
    static_assert(std::is_standard_layout_v<T>, "T must be in the standard layout");
    if constexpr (std::is_same_v<T, bool>) {
      unsigned char byte = 0;
      Take(&byte, 1, "a flag");
      *field = CheckedBool(byte);
    } else {
      Take(field, sizeof(T), "a field");
    }
  }

  void DeserializeString(std::string* field) {
    std::uint64_t const length = ReadLength("a string");
    if (length > remaining_) {
      throw Error("the model file ends inside a string");
    }
    field->assign(data_, static_cast<std::size_t>(length));
    Skip(static_cast<std::size_t>(length));
  }

  template <typename T>
  void DeserializeArray(ContiguousArray<T>* field) {
    std::uint64_t const count = ReadLength("an array");
    if (count > remaining_ / sizeof(T)) {
      throw Error("the model file is shorter than an array it declares");
    }
    auto const elements = static_cast<std::size_t>(count);
    field->Clear();
    field->Resize(elements);
    if (elements == 0) {
      return;
    }
    if constexpr (std::is_same_v<T, bool>) {
      for (std::size_t index = 0; index < elements; ++index) {
        (*field)[index] = CheckedBool(static_cast<unsigned char>(data_[index]));
      }
      Skip(elements);
    } else {
      Take(field->Data(), sizeof(T) * elements, "an array");
    }
  }

  void SkipOptionalField() {
    std::string name;
    DeserializeString(&name);
    std::uint64_t element_size = 0;
    std::uint64_t count = 0;
    DeserializeScalar(&element_size);
    DeserializeScalar(&count);
    if (element_size != 0 && count > remaining_ / element_size) {
      throw Error("the model file is shorter than an optional field it declares");
    }
    Skip(static_cast<std::size_t>(element_size * count));
  }

  std::size_t Remaining() const {
    return remaining_;
  }

 private:
  std::uint64_t ReadLength(char const* what) {
    std::uint64_t length = 0;
    Take(&length, sizeof(length), what);
    return length;
  }

  static bool CheckedBool(unsigned char byte) {
    if (byte > 1) {
      throw Error("a flag in the model file holds " + std::to_string(byte) + ", not 0 or 1");
    }
    return byte == 1;
  }

  void Take(void* destination, std::size_t size, char const* what) {
    if (size > remaining_) {
      throw Error(std::string("the model file ends inside ") + what);
    }
    std::memcpy(destination, data_, size);
    Skip(size);
  }

  void Skip(std::size_t size) {
    data_ += size;
    remaining_ -= size;
  }

  char const* data_;
  std::size_t remaining_;
};

}  // namespace anet_trees::detail::serializer

#endif  // ANET_TREES_DETAIL_BOUNDED_READER_H_
