#ifndef ANET_RUNTIME_MICRO_STATIC_VECTOR_H_
#define ANET_RUNTIME_MICRO_STATIC_VECTOR_H_

#include <array>
#include <cassert>
#include <cstddef>

#include "anet_runtime/micro/compatibility.h"  // for ANET_RUNTIME_ASSERT

namespace anet_runtime {
namespace micro {

template <typename T, std::size_t MaxSize>
class StaticVector {
  // A staticlly-allocated vector. Add to the interface as needed.

 private:
  std::array<T, MaxSize> array_;
  std::size_t size_{0};

 public:
  using iterator = typename decltype(array_)::iterator;
  using const_iterator = typename decltype(array_)::const_iterator;
  using pointer = typename decltype(array_)::pointer;
  using reference = typename decltype(array_)::reference;
  using const_reference = typename decltype(array_)::const_reference;

  StaticVector() {}

  StaticVector(std::initializer_list<T> values) {
    for (const T& v : values) {
      push_back(v);
    }
  }

  static constexpr std::size_t max_size() { return MaxSize; }
  std::size_t size() const { return size_; }
  bool full() const { return size() == max_size(); }
  iterator begin() { return array_.begin(); }
  const_iterator begin() const { return array_.begin(); }
  iterator end() { return begin() + size(); }
  const_iterator end() const { return begin() + size(); }
  pointer data() { return array_.data(); }
  reference operator[](int i) { return array_[i]; }
  const_reference operator[](int i) const { return array_[i]; }
  void clear() { size_ = 0; }

  template <std::size_t N>
  bool operator==(const StaticVector<T, N>& other) const {
    return std::equal(begin(), end(), other.begin(), other.end());
  }

  template <std::size_t N>
  bool operator!=(const StaticVector<T, N>& other) const {
    return !(*this == other);
  }

  void push_back(const T& t) {
    ANET_RUNTIME_ASSERT(!full());
    *end() = t;
    ++size_;
  }
};

template <typename T, typename... U>
StaticVector(T, U...) -> StaticVector<T, 1 + sizeof...(U)>;

}  // namespace micro

using micro::StaticVector;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_STATIC_VECTOR_H_
