#include "signal/src/kiss_fft_wrappers/kiss_fft_float.h"

#undef FIXED_POINT

#define kiss_fft_alloc anet_micro_runtime_kiss_fft_alloc_float
#define kiss_fft anet_micro_runtime_kiss_fft_float
#define kiss_fft_stride anet_micro_runtime_kiss_fft_stride_float
#define kiss_fft_cleanup anet_micro_runtime_kiss_fft_cleanup_float
#define kiss_fft_next_fast_size anet_micro_runtime_kiss_fft_next_fast_size_float
#define kiss_fftr_alloc anet_micro_runtime_kiss_fftr_alloc_float
#define kiss_fftr anet_micro_runtime_kiss_fftr_float
#define kiss_fftri anet_micro_runtime_kiss_fftri_float

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
// kiss_fft_alloc's int-vs-size_t overflow check compares signed and unsigned values.
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wcast-align"
#endif

namespace kiss_fft_float {
// NOLINTBEGIN(bugprone-suspicious-include)
#include "kiss_fft.c"
#if __has_include("kiss_fftr.c")
#include "kiss_fftr.c"
#else
#include "tools/kiss_fftr.c"
#endif
// NOLINTEND(bugprone-suspicious-include)

#undef kiss_fft_alloc
#undef kiss_fft
#undef kiss_fft_stride
#undef kiss_fft_cleanup
#undef kiss_fft_next_fast_size
#undef kiss_fftr_alloc
#undef kiss_fftr
#undef kiss_fftri

static_assert(sizeof(kiss_fft_cpx) == 2 * sizeof(float),
              "kiss_fft_float must be built with float kiss_fft_scalar");

kiss_fft_cfg kiss_fft_alloc(int nfft, int inverse_fft, void* mem,
                            size_t* lenmem) {
  return anet_micro_runtime_kiss_fft_alloc_float(nfft, inverse_fft, mem, lenmem);
}

void kiss_fft(kiss_fft_cfg cfg, const kiss_fft_cpx* fin, kiss_fft_cpx* fout) {
  anet_micro_runtime_kiss_fft_float(cfg, fin, fout);
}

void kiss_fft_stride(kiss_fft_cfg cfg, const kiss_fft_cpx* fin,
                     kiss_fft_cpx* fout, int fin_stride) {
  anet_micro_runtime_kiss_fft_stride_float(cfg, fin, fout, fin_stride);
}

void kiss_fft_cleanup() { anet_micro_runtime_kiss_fft_cleanup_float(); }

int kiss_fft_next_fast_size(int n) {
  return anet_micro_runtime_kiss_fft_next_fast_size_float(n);
}

kiss_fftr_cfg kiss_fftr_alloc(int nfft, int inverse_fft, void* mem,
                              size_t* lenmem) {
  return anet_micro_runtime_kiss_fftr_alloc_float(nfft, inverse_fft, mem, lenmem);
}

void kiss_fftr(kiss_fftr_cfg cfg, const kiss_fft_scalar* timedata,
               kiss_fft_cpx* freqdata) {
  anet_micro_runtime_kiss_fftr_float(cfg, timedata, freqdata);
}

void kiss_fftri(kiss_fftr_cfg cfg, const kiss_fft_cpx* freqdata,
                kiss_fft_scalar* timedata) {
  anet_micro_runtime_kiss_fftri_float(cfg, freqdata, timedata);
}
}  // namespace kiss_fft_float

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#undef FIXED_POINT
