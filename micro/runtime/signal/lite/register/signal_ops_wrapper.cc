#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

#include <cstdint>

#include "signal/lite/register/signal_ops_registerer.h"
#include "anet_runtime/mutable_op_resolver.h"

PYBIND11_MODULE(pywrap_signal_ops, m) {
  m.doc() = R"pbdoc(
    pywrap_signal_ops
    -----
  )pbdoc";
  m.def(
      "SignalOpsRegisterer",
      [](uintptr_t resolver) {
        anet_runtime::anet_micro_runtime_signal::lite::SignalOpsRegisterer(
            reinterpret_cast<anet_runtime::MutableOpResolver*>(resolver));
      },
      R"pbdoc(
        Signal op registerer function with the correct signature.
        Registers Signal custom ops.
      )pbdoc");
}
