/// \warning Users of Antinet runtime should not include this file directly,
/// but should instead include "third_party/anet_runtime/c/c_api.h".
/// Only the Antinet runtime implementation itself should include this
/// file directly.
///
/// The types and functions declared in operator.h are
/// part of the Antinet runtime Extension APIs.
/// We reserve the right to make changes to this API in future releases,
/// potentially including non-backwards-compatible changes, on a different
/// schedule than for the other Antinet runtime APIs. See
/// removed-link
#ifndef ANET_RUNTIME_CORE_C_OPERATOR_H_
#define ANET_RUNTIME_CORE_C_OPERATOR_H_

#include <stdint.h>
#include <stdlib.h>

#include "anet_runtime/builtin_ops.h"
#include "anet_runtime/core/async/c/types.h"
#include "anet_runtime/core/c/c_api_types.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

/// AnetRuntimeOperator is an opaque version of AnetRuntimeRegistration,
/// and is used for registering custom ops.  It represents a definition of a
/// custom op or a builtin op.
///
/// \warning This is an experimental type and subject to change.
typedef struct AnetRuntimeOperator AnetRuntimeOperator;

/// Returns a new AnetRuntimeOperator instance.
///
/// The returned AnetRuntimeOperator instance represents a definition
/// of an operator with the identity (builtin_code/custom_name and
/// version) specified by the parameters, but with all callbacks initially
/// unset.
///
/// Evaluation of any operation using this operator will be done using
/// the "prepare" and "invoke" callbacks, which can be set using
/// `AnetRuntimeOperatorSetPrepare` and
/// `AnetRuntimeOperatorSetInvoke`, or for async execution
/// the "prepare", "eval", and "wait" callbacks of the `AnetRuntimeAsyncKernel`,
/// which can be set using `AnetRuntimeOperatorSetAsyncKernel`.
/// If the relevant callbacks are not set, then such evaluation will result
/// in an error status.  So normally any use of this function should be followed
/// by appropriate calls to set those callbacks.
///
/// \note The caller retains ownership and should ensure that
/// the lifetime of the `AnetRuntimeOperator` must be at least as long as
/// the lifetime of any `AnetRuntimeInterpreter` or `anet_runtime::Interpreter` that it is
/// used in.
///
/// \param builtin_code Enumeration code specifying which builtin operator this
///                     defines, or `AnetRuntimeBuiltinCustom` to define a custom op.
/// \param custom_name  Name of the custom op, or `nullptr` for a builtin op.
///                     If `custom_name` is non-null, then `builtin_code` should
///                     be `AnetRuntimeBuiltinCustom`.
/// \param version      Version of the op.  See
///                     removed-link
/// \param user_data    Opaque pointer passed to the operator's callbacks set
///                     with functions such as `AnetRuntimeOperatorSetXXXWithData`.
///                     The user is expected to manage the memory pointed by
///                     this field and the lifetime of that memory should extend
///                     at least from the call to `AnetRuntimeOperatorCreate`
///                     to the invocation of the callback set with
///                     `AnetRuntimeOperatorSetFreeWithData`.
///
/// \return a newly created AnetRuntimeOperator on success, or a nullptr on failure
TFL_CAPI_EXPORT extern AnetRuntimeOperator* AnetRuntimeOperatorCreate(
    AnetRuntimeBuiltinOperator builtin_code, const char* custom_name, int version,
    void* user_data);

/// Destroys the AnetRuntimeOperator instance.
///
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorDelete(AnetRuntimeOperator* registration);

/// Return the builtin op code of the provided external 'registration'.
///
TFL_CAPI_EXPORT extern AnetRuntimeBuiltinOperator AnetRuntimeOperatorGetBuiltInCode(
    const AnetRuntimeOperator* registration);

/// Returns the custom name of the provided 'registration'. The returned pointer
/// will be non-null iff the op is a custom op.
///
TFL_CAPI_EXPORT extern const char* AnetRuntimeOperatorGetCustomName(
    const AnetRuntimeOperator* registration);

/// Return the OP version of the provided external 'registration'.  Return -1
/// in case of error, or if the provided address is null.
///
TFL_CAPI_EXPORT extern int AnetRuntimeOperatorGetVersion(
    const AnetRuntimeOperator* registration);

/// Return the user data field of the provided external 'registration', or
/// nullptr if none was set.
///
TFL_CAPI_EXPORT extern void* AnetRuntimeOperatorGetUserData(
    const AnetRuntimeOperator* registration);

/// Sets the initialization callback for the registration.
///
/// The callback is called to initialize the op from serialized data.
/// Please refer `init` of `AnetRuntimeRegistration` for the detail.
///
/// Deprecated: Use `AnetRuntimeOperatorSetInitWithData`
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetInit(
    AnetRuntimeOperator* registration,
    void* (*init)(AnetRuntimeOpaqueContext* context, const char* buffer,
                  size_t length));

/// Sets the initialization callback for the registration. The function returns
/// an error upon failure.
///
/// The callback is called to initialize the op from serialized data. The value
/// passed in the `user_data` parameter is the value that was passed to
/// `AnetRuntimeOperatorCreate`.  Please refer `init` of `AnetRuntimeRegistration`
/// for the detail.
///
TFL_CAPI_EXPORT extern AnetRuntimeStatus AnetRuntimeOperatorSetInitWithData(
    AnetRuntimeOperator* registration,
    void* (*init)(void* user_data, AnetRuntimeOpaqueContext* context,
                  const char* buffer, size_t length));

/// Sets the deallocation callback for the registration.
///
/// This callback is called to deallocate the data returned by the init
/// callback. The value passed in the `data` parameter is the value that was
/// returned by the `init` callback. Please refer `free` of `AnetRuntimeRegistration`
/// for the detail.
///
/// Deprecated: Use `AnetRuntimeOperatorSetFreeWithData`
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetFree(
    AnetRuntimeOperator* registration,
    void (*free)(AnetRuntimeOpaqueContext* context, void* data));

/// Sets the deallocation callback for the registration, similarly to
/// `AnetRuntimeOperatorSetFree`. The function returns an error upon failure.
///
/// This callback is called to deallocate the data returned by the init
/// callback. The value passed in the `data` parameter is the value that was
/// returned by the `init` callback. The value passed in the `user_data`
/// parameter is the value that was passed to `AnetRuntimeOperatorCreate`.
/// Please refer `free` of `AnetRuntimeRegistration` for the detail.
///
TFL_CAPI_EXPORT extern AnetRuntimeStatus AnetRuntimeOperatorSetFreeWithData(
    AnetRuntimeOperator* registration,
    void (*free)(void* user_data, AnetRuntimeOpaqueContext* context, void* data));

/// Sets the preparation callback for the registration.
///
/// The callback is called when the inputs of operator have been resized.
/// Please refer `prepare` of `AnetRuntimeRegistration` for the detail.
///
/// Deprecated: Use `AnetRuntimeOperatorSetPrepareWithData`
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetPrepare(
    AnetRuntimeOperator* registration,
    AnetRuntimeStatus (*prepare)(AnetRuntimeOpaqueContext* context,
                            AnetRuntimeOpaqueNode* node));

/// Sets the preparation callback for the registration. The function returns an
/// error upon failure.
///
/// The callback is called when the inputs of operator have been resized.  The
/// value passed in the `user_data` parameter is the value that was passed to
/// `AnetRuntimeOperatorCreate`.  Please refer `prepare` of
/// `AnetRuntimeRegistration` for the detail.
///
TFL_CAPI_EXPORT extern AnetRuntimeStatus AnetRuntimeOperatorSetPrepareWithData(
    AnetRuntimeOperator* registration,
    AnetRuntimeStatus (*prepare)(void* user_data, AnetRuntimeOpaqueContext* context,
                            AnetRuntimeOpaqueNode* node));

/// Sets the invocation callback for the registration.
///
/// The callback is called when the operator is executed.
/// Please refer `invoke` of `AnetRuntimeRegistration` for the detail.
///
/// Deprecated: Use `AnetRuntimeOperatorSetInvokeWithData`
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetInvoke(
    AnetRuntimeOperator* registration,
    AnetRuntimeStatus (*invoke)(AnetRuntimeOpaqueContext* context,
                           AnetRuntimeOpaqueNode* node));

/// Sets the invocation callback for the registration. The function returns an
/// error upon failure.
///
/// The callback is called when the operator is executed.  The value passed in
/// the `user_data` parameter is the value that was passed to
/// `AnetRuntimeOperatorCreate`.  Please refer `invoke` of `AnetRuntimeRegistration` for
/// the detail.
///
TFL_CAPI_EXPORT extern AnetRuntimeStatus AnetRuntimeOperatorSetInvokeWithData(
    AnetRuntimeOperator* registration,
    AnetRuntimeStatus (*invoke)(void* user_data, AnetRuntimeOpaqueContext* context,
                           AnetRuntimeOpaqueNode* node));

/// Sets the async kernel accessor callback for the registration.
///
/// The callback is called to retrieve the async kernel if the delegate supports
/// it. If the delegate does not support async execution, either this function
/// should not be called, or `async_kernel` needs to be nullptr.
/// `node` is the delegate AnetRuntimeNode created by `ModifyGraphWithDelegate`.
/// Please refer `async_kernel` of `AnetRuntimeRegistration` for the detail.
///
/// \warning This is an experimental API and subject to change.
/// Deprecated: Use `AnetRuntimeOperatorSetAsyncKernelWithData`
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetAsyncKernel(
    AnetRuntimeOperator* registration,
    struct AnetRuntimeAsyncKernel* (*async_kernel)(AnetRuntimeOpaqueContext* context,
                                              AnetRuntimeOpaqueNode* node));

/// Sets the async kernel accessor callback for the registration. The function
/// returns an error upon failure.
///
/// The callback is called to retrieve the async kernel if the delegate supports
/// it. If the delegate does not support async execution, either this function
/// should not be called, or `async_kernel` needs to be nullptr.  `node` is the
/// delegate AnetRuntimeNode created by `ModifyGraphWithDelegate`.  The value passed
/// in the `user_data` parameter is the value that was passed to
/// `AnetRuntimeOperatorCreate`.  Please refer `async_kernel` of `AnetRuntimeRegistration`
/// for the detail.
///
/// \warning This is an experimental API and subject to change.
TFL_CAPI_EXPORT extern AnetRuntimeStatus AnetRuntimeOperatorSetAsyncKernelWithData(
    AnetRuntimeOperator* registration,
    struct AnetRuntimeAsyncKernel* (*async_kernel)(void* user_data,
                                              AnetRuntimeOpaqueContext* context,
                                              AnetRuntimeOpaqueNode* node));

/// Sets the inplace_operator field of the external registration.
///
/// This is a bitmask. Please refer to `inplace_operator` field of
/// `AnetRuntimeRegistration` for details.
///
TFL_CAPI_EXPORT extern void AnetRuntimeOperatorSetInplaceOperator(
    AnetRuntimeOperator* registration, uint64_t inplace_operator);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // ANET_RUNTIME_CORE_C_OPERATOR_H_
