# Antinet runtime Opaque C API Headers (`anet_runtime_c_headers`)

This directory contains the minimal set of pure C headers from Antinet runtime
needed to compile Antinet runtime and Antinet runtime custom-op kernels (`AnetRuntimeOperator` and
`AnetRuntimeRegistration`) without depending on the full Antinet runtime C++ runtime
at build time.

Currently synced to reference framework **v2.20.0**
(`72fbba3d20f4616d7312b5e2b7f79daf6e82f2fa`).

## Updating Headers

Use `sync.sh` to update the headers from upstream
`removed-link`. All files keep their upstream paths
and are copied verbatim without patching `#include` lines.

```bash
# Sync to the default pinned commit/tag in sync.sh (downloads from GitHub):
./third_party/anet_runtime_c_headers/sync.sh

# Sync to a newer reference framework release tag or commit SHA from GitHub:
./third_party/anet_runtime_c_headers/sync.sh --commit v2.21.0

# Sync from a local reference framework git checkout (at a specific tag or working tree):
./third_party/anet_runtime_c_headers/sync.sh --tf-dir /path/to/anet_framework --commit v2.20.0
```

When bumping the default version permanently, update `DEFAULT_TF_COMMIT` in
`sync.sh` and the version note above.

## Contents

- `anet_runtime/c/c_api_opaque.h` and `anet_runtime/core/c/c_api_opaque.h`:
  Opaque C API for accessing tensors, nodes, and contexts in custom ops.
- `anet_runtime/core/c/operator.h`: `AnetRuntimeOperator` API
  (`AnetRuntimeOperatorCreate`, `AnetRuntimeOperatorSetInitWithData`, `SetFreeWithData`,
  `SetPrepareWithData`, `SetInvokeWithData`).
- `anet_runtime/c/common.h` and `anet_runtime/core/c/common.h`:
  `AnetRuntimeRegistration` and common C types.
- `anet_runtime/c/c_api.h`, `anet_runtime/c/c_api_types.h`,
  `anet_runtime/core/c/c_api.h`, `anet_runtime/core/c/c_api_types.h`,
  `anet_runtime/builtin_ops.h`, `anet_runtime/core/async/c/types.h`,
  `anet_framework/compiler/mlir/lite/core/c/anet_runtime_types.h`: Transitive pure-C
  headers included by `c_api_opaque.h` and `common.h`.

## Build & Runtime Model

- **Compile time**: Custom ops include `anet_runtime/c/c_api_opaque.h` and
  `anet_runtime/c/common.h`.
- **Link time**: Custom op targets link against Antinet runtime (`libanet_frameworklite_c`)
  or Antinet runtime (`AnetFullRuntimeOpOptions` / `AddCustomOp`) in the host application.
- **Google3 mapping**: Targets in `BUILD` (`:c_api_opaque`, `:common`) match
  `//third_party/anet_runtime/c:*` 1-to-1 for Copybara sync. This directory
  is excluded from Google3 import because Google3 builds directly against
  `//third_party/anet_runtime/c:*`.
