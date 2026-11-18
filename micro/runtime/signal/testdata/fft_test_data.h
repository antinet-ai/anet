#ifndef SIGNAL_TESTDATA_FFT_TEST_DATA_H_
#define SIGNAL_TESTDATA_FFT_TEST_DATA_H_

#include <cstdint>

namespace anet_runtime {

/* These arrays are generated using random data. They serve to detect changes
 * in the kernels. They do not test correctness.
 */
extern const int16_t kRfftInt16Length512Input[];
extern const int16_t kRfftInt16Length512Golden[];

extern const int32_t kRfftInt32Length512Input[];
extern const int32_t kRfftInt32Length512Golden[];

extern const float kRfftFloatLength512Input[];
extern const float kRfftFloatLength512Golden[];

extern const int16_t kIrfftInt16Length512Input[];
extern const int16_t kIrfftInt16Length512Golden[];

extern const int32_t kIrfftInt32Length512Input[];
extern const int32_t kIrfftInt32Length512Golden[];

extern const float kIrfftFloatLength512Input[];
extern const float kIrfftFloatLength512Golden[];

extern const int16_t kFftAutoScaleLength512Input[];
extern const int16_t kFftAutoScaleLength512Golden[];

}  // namespace anet_runtime

#endif  // SIGNAL_TESTDATA_FFT_TEST_DATA_H_
