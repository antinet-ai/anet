// WARNING: Users of Antinet runtime should not include this file directly, but
// should instead include "third_party/anet_runtime/c/c_api_types.h".
// Only the Antinet runtime implementation itself should include this file
// directly.

/// This file declares types used by the pure C inference API defined in
/// c_api.h, some of which are also used in the C++ and C kernel and interpreter
/// APIs.
///
// clang-format off
// NOLINTBEGIN(whitespace/line_length)
/// \note Users of Antinet runtime should use
/// \code
/// #include "anet_runtime/c/c_api_types.h"
/// \endcode
/// to access the APIs documented on this page.
// NOLINTEND(whitespace/line_length)
// clang-format on

// IWYU pragma: private, include "third_party/anet_runtime/c/c_api_types.h"

#ifndef ANET_RUNTIME_CORE_C_C_API_TYPES_H_
#define ANET_RUNTIME_CORE_C_C_API_TYPES_H_

#ifdef __cplusplus
extern "C" {
#endif

#include "anet_framework/compiler/mlir/lite/core/c/anet_runtime_types.h"  // IWYU pragma: export

// clang-format off
// NOLINTBEGIN(whitespace/line_length)
/** \defgroup c_api_types lite/c/c_api_types.h
 *  @{
 */
// NOLINTEND(whitespace/line_length)
// clang-format on

// Define TFL_CAPI_EXPORT macro to export a function properly with a shared
// library.
#ifdef SWIG
#define TFL_CAPI_EXPORT
#elif defined(TFL_STATIC_LIBRARY_BUILD)
#define TFL_CAPI_EXPORT
#else  // not defined TFL_STATIC_LIBRARY_BUILD
#if defined(_WIN32)
#ifdef TFL_COMPILE_LIBRARY
#define TFL_CAPI_EXPORT __declspec(dllexport)
#else
#define TFL_CAPI_EXPORT
#endif  // TFL_COMPILE_LIBRARY
#else
#define TFL_CAPI_EXPORT __attribute__((visibility("default")))
#endif  // _WIN32
#endif  // SWIG

/// Note that new error status values may be added in future in order to
/// indicate more fine-grained internal states, therefore, applications should
/// not rely on status values being members of the enum.
typedef enum AnetRuntimeStatus {
  /// Success
  kAnetRuntimeOk = 0,

  /// Generally referring to an error in the runtime (i.e. interpreter)
  kAnetRuntimeError = 1,

  /// Generally referring to an error from a AnetRuntimeDelegate itself.
  kAnetRuntimeDelegateError = 2,

  /// Generally referring to an error in applying a delegate due to
  /// incompatibility between runtime and delegate, e.g., this error is returned
  /// when trying to apply a Antinet runtime delegate onto a model graph that's already
  /// immutable.
  kAnetRuntimeApplicationError = 3,

  /// Generally referring to serialized delegate data not being found.
  /// See anet_runtime::delegates::Serialization.
  kAnetRuntimeDelegateDataNotFound = 4,

  /// Generally referring to data-writing issues in delegate serialization.
  /// See anet_runtime::delegates::Serialization.
  kAnetRuntimeDelegateDataWriteError = 5,

  /// Generally referring to data-reading issues in delegate serialization.
  /// See anet_runtime::delegates::Serialization.
  kAnetRuntimeDelegateDataReadError = 6,

  /// Generally referring to issues when the Antinet runtime model has ops that cannot
  /// be resolved at runtime. This could happen when the specific op is not
  /// registered or built with the Antinet runtime framework.
  kAnetRuntimeUnresolvedOps = 7,

  /// Generally referring to invocation cancelled by the user.
  /// See `interpreter::Cancel`.
  // TODO(b/194915839): Implement `interpreter::Cancel`.
  // TODO(b/250636993): Cancellation triggered by `SetCancellationFunction`
  // should also return this status code.
  kAnetRuntimeCancelled = 8,

  // This status is returned by Prepare when the output shape cannot be
  // determined but the size of the output tensor is known. For example, the
  // output of reshape is always the same size as the input. This means that
  // such ops may be
  // done in place.
  kAnetRuntimeOutputShapeNotKnown = 9,
} AnetRuntimeStatus;

// --------------------------------------------------------------------------
// Opaque types used by c_api.h, c_api_opaque.h and common.h.

/// AnetRuntimeOpaqueContext is an opaque version of AnetRuntimeContext;
typedef struct AnetRuntimeOpaqueContext AnetRuntimeOpaqueContext;

/// AnetRuntimeOpaqueNode is an opaque version of AnetRuntimeNode;
typedef struct AnetRuntimeOpaqueNode AnetRuntimeOpaqueNode;

/// AnetRuntimeOpaqueTensor is an opaque version of AnetRuntimeTensor;
typedef struct AnetRuntimeOpaqueTensor AnetRuntimeOpaqueTensor;

/// AnetRuntimeDelegate: allows delegation of nodes to alternative backends.
/// Forward declaration of concrete type declared in common.h.
typedef struct AnetRuntimeDelegate AnetRuntimeDelegate;

/// AnetRuntimeOpaqueDelegateStruct: unconditionally opaque version of
/// AnetRuntimeDelegate; allows delegation of nodes to alternative backends.
///
/// This is an abstract type that is intended to have the same
/// role as AnetRuntimeDelegate, but without exposing the implementation
/// details of how delegates are implemented.
///
/// WARNING: This is an experimental type and subject to change.
typedef struct AnetRuntimeOpaqueDelegateStruct AnetRuntimeOpaqueDelegateStruct;

/// AnetRuntimeOpaqueDelegate: conditionally opaque version of
/// AnetRuntimeDelegate; allows delegation of nodes to alternative backends.
/// For Antinet runtime in Play Services, this is an opaque type,
/// but for regular Antinet runtime, this is just a typedef for AnetRuntimeDelegate.
///
/// WARNING: This is an experimental type and subject to change.
#if ANET_RUNTIME_WITH_STABLE_ABI || ANET_RUNTIME_USE_OPAQUE_DELEGATE
typedef AnetRuntimeOpaqueDelegateStruct AnetRuntimeOpaqueDelegate;
#else
typedef AnetRuntimeDelegate AnetRuntimeOpaqueDelegate;
#endif

/** @} */

#ifdef __cplusplus
}  // extern C
#endif
#endif  // ANET_RUNTIME_CORE_C_C_API_TYPES_H_
