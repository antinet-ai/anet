#include "signal/lite/register/signal_ops_registerer.h"

#include "signal/lite/kernels/signal_ops.h"
#include "anet_runtime/mutable_op_resolver.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {

extern "C" void SignalOpsRegisterer(::anet_runtime::MutableOpResolver* resolver) {
  resolver->AddCustom("SignalDelay", Register_DELAY());
  resolver->AddCustom("SignalEnergy", Register_ENERGY());
  resolver->AddCustom("SignalFftAutoScale", Register_FFT_AUTO_SCALE());
  resolver->AddCustom("SignalFilterBank", Register_FILTER_BANK());
  resolver->AddCustom("SignalFilterBankLog", Register_FILTER_BANK_LOG());
  resolver->AddCustom("SignalFilterBankSpectralSubtraction",
                      Register_FILTER_BANK_SPECTRAL_SUBTRACTION());
  resolver->AddCustom("SignalFilterBankSquareRoot",
                      Register_FILTER_BANK_SQUARE_ROOT());
  resolver->AddCustom("SignalFramer", Register_FRAMER());
  resolver->AddCustom("SignalIrfft", Register_IRFFT());
  resolver->AddCustom("SignalOverlapAdd", Register_OVERLAP_ADD());
  resolver->AddCustom("SignalPCAN", Register_PCAN());
  resolver->AddCustom("SignalRfft", Register_RFFT());
  resolver->AddCustom("SignalStacker", Register_STACKER());
  resolver->AddCustom("SignalWindow", Register_WINDOW());
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
