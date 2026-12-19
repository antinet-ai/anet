#ifndef SIGNAL_LITE_KERNELS_SIGNAL_OPS_H_
#define SIGNAL_LITE_KERNELS_SIGNAL_OPS_H_

#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {

AnetRuntimeOperator* CreateDelayOperator();
AnetRuntimeOperator* CreateEnergyOperator();
AnetRuntimeOperator* CreateFftAutoScaleOperator();
AnetRuntimeOperator* CreateFilterBankOperator();
AnetRuntimeOperator* CreateFilterBankLogOperator();
AnetRuntimeOperator* CreateFilterBankSpectralSubtractionOperator();
AnetRuntimeOperator* CreateFilterBankSquareRootOperator();
AnetRuntimeOperator* CreateFramerOperator();
AnetRuntimeOperator* CreateIrfftOperator();
AnetRuntimeOperator* CreateOverlapAddOperator();
AnetRuntimeOperator* CreatePcanOperator();
AnetRuntimeOperator* CreateRfftOperator();
AnetRuntimeOperator* CreateStackerOperator();
AnetRuntimeOperator* CreateWindowOperator();

::AnetRuntimeRegistration* Register_DELAY();
::AnetRuntimeRegistration* Register_ENERGY();
::AnetRuntimeRegistration* Register_FFT_AUTO_SCALE();
::AnetRuntimeRegistration* Register_FILTER_BANK();
::AnetRuntimeRegistration* Register_FILTER_BANK_LOG();
::AnetRuntimeRegistration* Register_FILTER_BANK_SPECTRAL_SUBTRACTION();
::AnetRuntimeRegistration* Register_FILTER_BANK_SQUARE_ROOT();
::AnetRuntimeRegistration* Register_FRAMER();
::AnetRuntimeRegistration* Register_IRFFT();
::AnetRuntimeRegistration* Register_OVERLAP_ADD();
::AnetRuntimeRegistration* Register_PCAN();
::AnetRuntimeRegistration* Register_RFFT();
::AnetRuntimeRegistration* Register_STACKER();
::AnetRuntimeRegistration* Register_WINDOW();

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_LITE_KERNELS_SIGNAL_OPS_H_
