#ifndef SIGNAL_SRC_COMPLEX_H_
#define SIGNAL_SRC_COMPLEX_H_

#include <stdint.h>

// We would use the standard complex type in complex.h, but there's
// no guarantee that all architectures will support it.
template <typename T>
struct Complex {
  T real;
  T imag;
};

#endif  // SIGNAL_SRC_COMPLEX_H_
