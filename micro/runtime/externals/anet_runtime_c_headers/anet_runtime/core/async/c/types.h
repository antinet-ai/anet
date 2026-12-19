#ifndef ANET_RUNTIME_CORE_ASYNC_C_TYPES_H_
#define ANET_RUNTIME_CORE_ASYNC_C_TYPES_H_

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

/// Opaque type for AnetRuntimeAsyncKernel.
typedef struct AnetRuntimeAsyncKernel AnetRuntimeAsyncKernel;

/// Opaque type for AnetRuntimeExecutionTask.
///
/// See anet_runtime/core/async/c/task.h
/// NOTE: AnetRuntimeExecutionTask is NOT thread-safe.
typedef struct AnetRuntimeExecutionTask AnetRuntimeExecutionTask;

/// Enum tag for specifying whether a tensor is the input or output to the
/// model.
typedef enum AnetRuntimeIoType {
  kAnetRuntimeIoTypeUnknown = 0,
  kAnetRuntimeIoTypeInput = 1,
  kAnetRuntimeIoTypeOutput = 2,
} AnetRuntimeIoType;

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // ANET_RUNTIME_CORE_ASYNC_C_TYPES_H_
