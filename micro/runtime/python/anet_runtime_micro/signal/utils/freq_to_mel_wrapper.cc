#include <math.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

namespace py = pybind11;

namespace anet_runtime {
namespace {

// Convert a `freq` in Hz to its value on the Mel scale.
// See: https://en.wikipedia.org/wiki/Mel_scale
// This function is only intended to be used wrapped as the python freq_to_mel
// Why can't we just implement it in Python/numpy?
// The original "Speech Micro" code is written in C and uses 32-bit 'float'
// C types. Python's builtin floating point type is 64-bit wide, which results
// in small differences in the output of the Python and C log() functions.
// A Py wrapper is used in order to establish bit exactness with "Speech Micro",
// while recognizing the slight loss in precision.
float FreqToMel(float freq) { return 1127.0f * log1pf(freq / 700.0f); }

}  // namespace
}  // namespace anet_runtime

PYBIND11_MODULE(freq_to_mel_wrapper, m) {
  m.doc() = "freq_to_mel_wrapper";
  m.def("freq_to_mel", &anet_runtime::FreqToMel,
        "Convert a `freq` in Hz to its value on the Mel scale.",
        py::arg("freq"));
}
