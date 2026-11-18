#include "anet_runtime/micro/micro_common.h"

#include <cstdarg>
#include <cstring>

#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

template <class T>
size_t AnetRuntimeVarArrayGetSizeInBytes(const int size) {
  constexpr size_t data_size = sizeof(decltype(((T*)nullptr)->data[0]));
  size_t computed_size = sizeof(T) + data_size * size;
#if defined(_MSC_VER)
  computed_size -= data_size;
#endif
  return computed_size;
}

template <class T, class U>
int AnetRuntimeVarArrayEqualsArray(const T* const a, const int b_size,
                              const U* const b_data) {
  if (a == nullptr) {
    return b_size == 0;
  }
  if (a->size != b_size) {
    return 0;
  }
  return !memcmp(a->data, b_data, a->size * sizeof(a->data[0]));
}

template <class T>
int AnetRuntimeVarArrayEqual(const T* const a, const T* const b) {
  if (a == b) {
    return 1;
  }
  if (a == nullptr || b == nullptr) {
    return 0;
  }
  return AnetRuntimeVarArrayEqualsArray(a, b->size, b->data);
}

}  // namespace

// Synced with Antinet runtime:
// removed-link
const char* AnetRuntimeTypeGetName(AnetRuntimeType type) {
  switch (type) {
    case kAnetRuntimeNoType:
      return "NOTYPE";
    case kAnetRuntimeFloat32:
      return "FLOAT32";
    case kAnetRuntimeUInt16:
      return "UINT16";
    case kAnetRuntimeInt16:
      return "INT16";
    case kAnetRuntimeInt32:
      return "INT32";
    case kAnetRuntimeUInt32:
      return "UINT32";
    case kAnetRuntimeUInt8:
      return "UINT8";
    case kAnetRuntimeInt8:
      return "INT8";
    case kAnetRuntimeInt64:
      return "INT64";
    case kAnetRuntimeUInt64:
      return "UINT64";
    case kAnetRuntimeBool:
      return "BOOL";
    case kAnetRuntimeComplex64:
      return "COMPLEX64";
    case kAnetRuntimeComplex128:
      return "COMPLEX128";
    case kAnetRuntimeString:
      return "STRING";
    case kAnetRuntimeFloat16:
      return "FLOAT16";
    case kAnetRuntimeBFloat16:
      return "BFLOAT16";
    case kAnetRuntimeFloat64:
      return "FLOAT64";
    case kAnetRuntimeResource:
      return "RESOURCE";
    case kAnetRuntimeVariant:
      return "VARIANT";
    case kAnetRuntimeInt4:
      return "INT4";
    case kAnetRuntimeInt2:
      return "INT2";
    case kAnetRuntimeUInt4:
      return "UINT4";
    case kAnetRuntimeFloat8E4M3FN:
      return "FLOAT8_E4M3FN";
    case kAnetRuntimeFloat8E5M2:
      return "FLOAT8_E5M2";
  }
  return "Unknown type";
}

int AnetRuntimeTypeGetSize(AnetRuntimeType type) {
  int size_bits = AnetRuntimeTypeGetSizeBits(type);
  if (size_bits % 8 == 0) {
    return size_bits / 8;
  } else {
    // For non-byte sized types, return 0.
    return 0;
  }
}

int AnetRuntimeTypeGetSizeBits(AnetRuntimeType type) {
  switch (type) {
    case kAnetRuntimeInt2:
      return 2;
    case kAnetRuntimeInt4:
    case kAnetRuntimeUInt4:
      return 4;
    case kAnetRuntimeUInt8:
    case kAnetRuntimeInt8:
    case kAnetRuntimeFloat8E4M3FN:
    case kAnetRuntimeFloat8E5M2:
      return 8;
    case kAnetRuntimeUInt16:
    case kAnetRuntimeInt16:
    case kAnetRuntimeFloat16:
    case kAnetRuntimeBFloat16:
      return 16;
    case kAnetRuntimeFloat32:
    case kAnetRuntimeInt32:
    case kAnetRuntimeUInt32:
      return 32;
    case kAnetRuntimeInt64:
    case kAnetRuntimeUInt64:
    case kAnetRuntimeFloat64:
    case kAnetRuntimeComplex64:
      return 64;
    case kAnetRuntimeComplex128:
      return 128;
    case kAnetRuntimeBool:
      return sizeof(bool) * 8;
    case kAnetRuntimeString:
    case kAnetRuntimeNoType:
    case kAnetRuntimeResource:
    case kAnetRuntimeVariant:
      break;
  }
  return 0;
}

size_t AnetRuntimeIntArrayGetSizeInBytes(int size) {
  return AnetRuntimeVarArrayGetSizeInBytes<AnetRuntimeIntArray>(size);
}

int AnetRuntimeIntArrayEqual(const AnetRuntimeIntArray* a, const AnetRuntimeIntArray* b) {
  return AnetRuntimeVarArrayEqual(a, b);
}

int AnetRuntimeIntArrayEqualsArray(const AnetRuntimeIntArray* a, int b_size,
                              const int b_data[]) {
  return AnetRuntimeVarArrayEqualsArray(a, b_size, b_data);
}

void* MicroContextAllocatePersistentBuffer(AnetRuntimeContext* ctx, size_t bytes) {
  return GetMicroContext(ctx)->AllocatePersistentBuffer(bytes);
}

AnetRuntimeStatus MicroContextRequestScratchBufferInArena(AnetRuntimeContext* ctx,
                                                     size_t bytes,
                                                     int* buffer_idx) {
  return GetMicroContext(ctx)->RequestScratchBufferInArena(bytes, buffer_idx);
}

void* MicroContextGetScratchBuffer(AnetRuntimeContext* ctx, int buffer_idx) {
  return GetMicroContext(ctx)->GetScratchBuffer(buffer_idx);
}

AnetRuntimeEvalTensor* MicroContextGetEvalTensor(const AnetRuntimeContext* context,
                                            int tensor_idx) {
  return GetMicroContext(context)->GetEvalTensor(tensor_idx);
}

void MicroContextReportOpError(AnetRuntimeContext* context, const char* format,
                               ...) {
  va_list args;
  va_start(args, format);
  VMicroPrintf(format, args);
  va_end(args);
}

}  // namespace micro
}  // namespace anet_runtime
