#ifndef ANET_RUNTIME_C_C_API_H_
#define ANET_RUNTIME_C_C_API_H_

/// \file
///
/// C API for Antinet runtime.
///
/// For documentation, see anet_runtime/core/c/c_api.h

#include "anet_runtime/core/c/c_api.h"

#ifndef DOYXGEN_SKIP
// For backwards compatibility.
// Deprecated. Use the names starting with AnetRuntimeOperator instead.
#ifdef __cplusplus
using AnetRuntimeRegistrationExternal = AnetRuntimeOperator;
// NOLINTBEGIN
const auto AnetRuntimeRegistrationExternalCreate = AnetRuntimeOperatorCreate;
const auto AnetRuntimeRegistrationExternalGetBuiltInCode =
    AnetRuntimeOperatorGetBuiltInCode;
const auto AnetRuntimeRegistrationExternalGetVersion = AnetRuntimeOperatorGetVersion;
const auto AnetRuntimeRegistrationExternalDelete = AnetRuntimeOperatorDelete;
const auto AnetRuntimeRegistrationExternalSetInit = AnetRuntimeOperatorSetInit;
const auto AnetRuntimeRegistrationExternalSetFree = AnetRuntimeOperatorSetFree;
const auto AnetRuntimeRegistrationExternalSetPrepare = AnetRuntimeOperatorSetPrepare;
const auto AnetRuntimeRegistrationExternalSetInvoke = AnetRuntimeOperatorSetInvoke;
const auto AnetRuntimeRegistrationExternalGetCustomName =
    AnetRuntimeOperatorGetCustomName;
// NOLINTEND
#else
typedef AnetRuntimeOperator AnetRuntimeRegistrationExternal;
#define AnetRuntimeRegistrationExternalCreate AnetRuntimeOperatorCreate
#define AnetRuntimeRegistrationExternalGetBuiltInCode AnetRuntimeOperatorGetBuiltInCode
#define AnetRuntimeRegistrationExternalGetVersion AnetRuntimeOperatorGetVersion
#define AnetRuntimeRegistrationExternalDelete AnetRuntimeOperatorDelete
#define AnetRuntimeRegistrationExternalSetInit AnetRuntimeOperatorSetInit
#define AnetRuntimeRegistrationExternalSetFree AnetRuntimeOperatorSetFree
#define AnetRuntimeRegistrationExternalSetPrepare AnetRuntimeOperatorSetPrepare
#define AnetRuntimeRegistrationExternalSetInvoke AnetRuntimeOperatorSetInvoke
#define AnetRuntimeRegistrationExternalGetCustomName AnetRuntimeOperatorGetCustomName
#endif  // __cplusplus
#endif  // DOYXGEN_SKIP

#endif  // ANET_RUNTIME_C_C_API_H_
