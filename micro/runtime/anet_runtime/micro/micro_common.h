#ifndef ANET_RUNTIME_MICRO_MICRO_COMMON_H_
#define ANET_RUNTIME_MICRO_MICRO_COMMON_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef kAnetRuntimeOptionalTensor
#define kAnetRuntimeOptionalTensor (-1)
#endif

#ifndef ANET_RUNTIME_KERNEL_LOG
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
#define ANET_RUNTIME_KERNEL_LOG(context, ...)            \
  do {                                              \
    (context)->ReportError((context), __VA_ARGS__); \
  } while (false)
#else
#define ANET_RUNTIME_KERNEL_LOG(context, ...)
#endif
#endif  // ANET_RUNTIME_KERNEL_LOG

#ifndef ANET_RUNTIME_MAYBE_KERNEL_LOG
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
#define ANET_RUNTIME_MAYBE_KERNEL_LOG(context, ...)        \
  do {                                                \
    if ((context) != nullptr) {                       \
      (context)->ReportError((context), __VA_ARGS__); \
    }                                                 \
  } while (false)
#else
#define ANET_RUNTIME_MAYBE_KERNEL_LOG(context, ...)
#endif
#endif  // ANET_RUNTIME_MAYBE_KERNEL_LOG

#ifndef ANET_RUNTIME_ENSURE_STATUS
#define ANET_RUNTIME_ENSURE_STATUS(a) \
  do {                           \
    AnetRuntimeStatus s = (a);        \
    if (s != kAnetRuntimeOk) {        \
      return s;                  \
    }                            \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE
#define ANET_RUNTIME_ENSURE(context, a)                                      \
  do {                                                                  \
    if (!(a)) {                                                         \
      ANET_RUNTIME_KERNEL_LOG((context), "%s:%d %s was not true.", __FILE__, \
                         __LINE__, #a);                                 \
      return kAnetRuntimeError;                                              \
    }                                                                   \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE_MSG
#define ANET_RUNTIME_ENSURE_MSG(context, value, ...)                \
  do {                                                         \
    if (!(value)) {                                            \
      ANET_RUNTIME_KERNEL_LOG((context), __FILE__ " " __VA_ARGS__); \
      return kAnetRuntimeError;                                     \
    }                                                          \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE_OK
#define ANET_RUNTIME_ENSURE_OK(context, a) \
  do {                                \
    AnetRuntimeStatus s = (a);             \
    if (s != kAnetRuntimeOk) {             \
      return s;                       \
    }                                 \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE_EQ
#define ANET_RUNTIME_ENSURE_EQ(context, a, b)                                   \
  do {                                                                     \
    if ((a) != (b)) {                                                      \
      ANET_RUNTIME_KERNEL_LOG((context), "%s:%d %s != %s (%d != %d)", __FILE__, \
                         __LINE__, #a, #b, (a), (b));                      \
      return kAnetRuntimeError;                                                 \
    }                                                                      \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE_TYPES_EQ
#define ANET_RUNTIME_ENSURE_TYPES_EQ(context, a, b)                             \
  do {                                                                     \
    if ((a) != (b)) {                                                      \
      ANET_RUNTIME_KERNEL_LOG((context), "%s:%d %s != %s (%s != %s)", __FILE__, \
                         __LINE__, #a, #b, AnetRuntimeTypeGetName(a),           \
                         AnetRuntimeTypeGetName(b));                            \
      return kAnetRuntimeError;                                                 \
    }                                                                      \
  } while (0)
#endif

#ifndef ANET_RUNTIME_ENSURE_NEAR
#define ANET_RUNTIME_ENSURE_NEAR(context, a, b, epsilon)                          \
  do {                                                                       \
    auto delta = ((a) > (b)) ? ((a) - (b)) : ((b) - (a));                    \
    if (delta > (epsilon)) {                                                 \
      ANET_RUNTIME_KERNEL_LOG((context), "%s:%d %s not near %s (%f != %f)",       \
                         __FILE__, __LINE__, #a, #b, static_cast<double>(a), \
                         static_cast<double>(b));                            \
      return kAnetRuntimeError;                                                   \
    }                                                                        \
  } while (0)
#endif

#ifdef __cplusplus
namespace anet_runtime {
namespace micro {
#endif

// Synced with Antinet runtime (also update `AnetRuntimeTypeGetName` in `micro_common.cc`):
// removed-link
typedef enum {
  kAnetRuntimeNoType = 0,
  kAnetRuntimeFloat32 = 1,
  kAnetRuntimeInt32 = 2,
  kAnetRuntimeUInt8 = 3,
  kAnetRuntimeInt64 = 4,
  kAnetRuntimeString = 5,
  kAnetRuntimeBool = 6,
  kAnetRuntimeInt16 = 7,
  kAnetRuntimeComplex64 = 8,
  kAnetRuntimeInt8 = 9,
  kAnetRuntimeFloat16 = 10,
  kAnetRuntimeFloat64 = 11,
  kAnetRuntimeComplex128 = 12,
  kAnetRuntimeUInt64 = 13,
  kAnetRuntimeResource = 14,
  kAnetRuntimeVariant = 15,
  kAnetRuntimeUInt32 = 16,
  kAnetRuntimeUInt16 = 17,
  kAnetRuntimeInt4 = 18,
  kAnetRuntimeBFloat16 = 19,
  kAnetRuntimeInt2 = 20,
  kAnetRuntimeUInt4 = 21,
  kAnetRuntimeFloat8E4M3FN = 22,
  kAnetRuntimeFloat8E5M2 = 23,
} AnetRuntimeType;

typedef struct AnetRuntimeQuantizationParams {
  float scale;
  int32_t zero_point;
} AnetRuntimeQuantizationParams;

typedef enum AnetRuntimeStatus {
  kAnetRuntimeOk = 0,
  kAnetRuntimeError = 1,
  kAnetRuntimeAbort = 15,
} AnetRuntimeStatus;

// Forward declarations
struct AnetRuntimeContext;
typedef struct AnetRuntimeContext AnetRuntimeContext;
struct AnetRuntimeNode;
typedef struct AnetRuntimeNode AnetRuntimeNode;

typedef struct AnetRuntimeIntArray {
  int size;
#if defined(_MSC_VER)
  int data[1];
#elif (!defined(__clang__) && defined(__GNUC__) && __GNUC__ == 6 && \
       __GNUC_MINOR__ >= 1) ||                                      \
    defined(HEXAGON) ||                                             \
    (defined(__clang__) && __clang_major__ == 7 && __clang_minor__ == 1)
  int data[0];
#else
  int data[];
#endif
} AnetRuntimeIntArray;

size_t AnetRuntimeIntArrayGetSizeInBytes(int size);
int AnetRuntimeIntArrayEqual(const AnetRuntimeIntArray* a, const AnetRuntimeIntArray* b);
int AnetRuntimeIntArrayEqualsArray(const AnetRuntimeIntArray* a, int b_size,
                              const int b_data[]);

typedef struct AnetRuntimeFloatArray {
  int size;
#if defined(_MSC_VER)
  float data[1];
#elif (!defined(__clang__) && defined(__GNUC__) && __GNUC__ == 6 && \
       __GNUC_MINOR__ >= 1) ||                                      \
    defined(HEXAGON) ||                                             \
    (defined(__clang__) && __clang_major__ == 7 && __clang_minor__ == 1)
  float data[0];
#else
  float data[];
#endif
} AnetRuntimeFloatArray;

typedef struct AnetRuntimeComplex64 {
  float re, im;
} AnetRuntimeComplex64;

typedef struct AnetRuntimeComplex128 {
  double re, im;
} AnetRuntimeComplex128;

typedef struct AnetRuntimeFloat16 {
  uint16_t data;
} AnetRuntimeFloat16;

typedef struct AnetRuntimeBFloat16 {
  uint16_t data;
} AnetRuntimeBFloat16;

const char* AnetRuntimeTypeGetName(AnetRuntimeType type);

// Return the size of given type in bytes. Return 0 in case of string or
// sub-byte types.
int AnetRuntimeTypeGetSize(AnetRuntimeType type);

// Return the size of given type in bits. Returns 0 in case of string.
int AnetRuntimeTypeGetSizeBits(AnetRuntimeType type);

typedef enum AnetRuntimeQuantizationType {
  kAnetRuntimeNoQuantization = 0,
  kAnetRuntimeAffineQuantization = 1,
  kAnetRuntimeBlockwiseQuantization = 2,
  kAnetRuntimeMultiAxisQuantization = 3,
} AnetRuntimeQuantizationType;

typedef struct AnetRuntimeQuantization {
  AnetRuntimeQuantizationType type;
  void* params;
} AnetRuntimeQuantization;

typedef struct AnetRuntimeAffineQuantization {
  AnetRuntimeFloatArray* scale;
  AnetRuntimeIntArray* zero_point;
  int32_t quantized_dimension;
} AnetRuntimeAffineQuantization;

typedef struct AnetRuntimeBlockwiseQuantization {
  int32_t scale;
  int32_t zero_point;
  int32_t blocksize;
  int32_t quantized_dimension;
} AnetRuntimeBlockwiseQuantization;

typedef struct AnetRuntimeMultiAxisQuantization {
  int32_t scales;
  int32_t zero_points;
  int32_t blocksize;
  AnetRuntimeIntArray* quantized_dimensions;
} AnetRuntimeMultiAxisQuantization;

typedef union AnetRuntimePtrUnion {
  int32_t* i32;
  uint32_t* u32;
  int64_t* i64;
  uint64_t* u64;
  float* f;
  AnetRuntimeFloat16* f16;
  AnetRuntimeBFloat16* bf16;
  double* f64;
  char* raw;
  const char* raw_const;
  uint8_t* uint8;
  bool* b;
  int16_t* i16;
  uint16_t* ui16;
  AnetRuntimeComplex64* c64;
  AnetRuntimeComplex128* c128;
  int8_t* int8;
  void* data;
} AnetRuntimePtrUnion;

typedef enum AnetRuntimeAllocationType {
  kAnetRuntimeMemNone = 0,
  kAnetRuntimeMmapRo,
  kAnetRuntimeArenaRw,
  kAnetRuntimeArenaRwPersistent,
  kAnetRuntimePersistentRo,
} AnetRuntimeAllocationType;

typedef struct AnetRuntimeTensor {
  AnetRuntimeQuantization quantization;
  AnetRuntimeQuantizationParams params;
  AnetRuntimePtrUnion data;
  AnetRuntimeIntArray* dims;
  size_t bytes;
  AnetRuntimeType type;
  AnetRuntimeAllocationType allocation_type;
  bool is_variable;
} AnetRuntimeTensor;

typedef struct AnetRuntimeEvalTensor {
  AnetRuntimePtrUnion data;
  AnetRuntimeIntArray* dims;
  AnetRuntimeType type;
} AnetRuntimeEvalTensor;

typedef struct AnetRuntimeNode {
  AnetRuntimeIntArray* inputs;
  AnetRuntimeIntArray* outputs;
  AnetRuntimeIntArray* intermediates;
  void* user_data;
  void* builtin_data;
  const void* custom_initial_data;
  int custom_initial_data_size;
} AnetRuntimeNode;

// ANET_MICRO_RUNTIMERegistration defines the API that ANET_MICRO_RUNTIME kernels need to implement.
typedef struct ANET_MICRO_RUNTIMERegistration {
  void* (*init)(AnetRuntimeContext* context, const char* buffer, size_t length);
  void (*free)(AnetRuntimeContext* context, void* buffer);
  AnetRuntimeStatus (*prepare)(AnetRuntimeContext* context, AnetRuntimeNode* node);
  AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node);
  void (*reset)(AnetRuntimeContext* context, void* buffer);
  int32_t builtin_code;
  const char* custom_name;
} ANET_MICRO_RUNTIMERegistration;

typedef struct ANET_MICRO_RUNTIMEInferenceRegistration {
  AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node);
  void (*reset)(AnetRuntimeContext* context, void* buffer);
} ANET_MICRO_RUNTIMEInferenceRegistration;

#ifdef __cplusplus
void* MicroContextAllocatePersistentBuffer(AnetRuntimeContext* ctx, size_t bytes);
AnetRuntimeStatus MicroContextRequestScratchBufferInArena(AnetRuntimeContext* ctx,
                                                     size_t bytes,
                                                     int* buffer_idx);
void* MicroContextGetScratchBuffer(AnetRuntimeContext* ctx, int buffer_idx);
AnetRuntimeEvalTensor* MicroContextGetEvalTensor(const AnetRuntimeContext* context,
                                            int tensor_idx);
void MicroContextReportOpError(AnetRuntimeContext* context, const char* format, ...);
#endif  // __cplusplus

typedef struct AnetRuntimeContext {
#ifdef __cplusplus
  void* impl_ = nullptr;

  template <auto Fn>
  struct Method {
    using FnType = decltype(Fn);
    template <typename... Args>
    auto operator()(Args... args) const {
      return Fn(args...);
    }
    constexpr operator FnType() const noexcept { return Fn; }
    constexpr bool operator!=(decltype(nullptr)) const noexcept { return true; }
    constexpr bool operator==(decltype(nullptr)) const noexcept {
      return false;
    }
    friend constexpr bool operator!=(decltype(nullptr), Method) noexcept {
      return true;
    }
    friend constexpr bool operator==(decltype(nullptr), Method) noexcept {
      return false;
    }
    explicit constexpr operator bool() const noexcept { return true; }
  };

  static constexpr Method<&MicroContextReportOpError> ReportError{};
  static constexpr Method<&MicroContextAllocatePersistentBuffer>
      AllocatePersistentBuffer{};
  static constexpr Method<&MicroContextRequestScratchBufferInArena>
      RequestScratchBufferInArena{};
  static constexpr Method<&MicroContextGetScratchBuffer> GetScratchBuffer{};
  static constexpr Method<&MicroContextGetEvalTensor> GetEvalTensor{};
#else
  void* impl_;
#endif  // __cplusplus
} AnetRuntimeContext;

#ifdef __cplusplus
}  // namespace micro

using micro::kAnetRuntimeAbort;
using micro::kAnetRuntimeAffineQuantization;
using micro::kAnetRuntimeArenaRw;
using micro::kAnetRuntimeArenaRwPersistent;
using micro::kAnetRuntimeBFloat16;
using micro::kAnetRuntimeBlockwiseQuantization;
using micro::kAnetRuntimeBool;
using micro::kAnetRuntimeComplex128;
using micro::kAnetRuntimeComplex64;
using micro::kAnetRuntimeError;
using micro::kAnetRuntimeFloat16;
using micro::kAnetRuntimeFloat32;
using micro::kAnetRuntimeFloat64;
using micro::kAnetRuntimeFloat8E4M3FN;
using micro::kAnetRuntimeFloat8E5M2;
using micro::kAnetRuntimeInt16;
using micro::kAnetRuntimeInt2;
using micro::kAnetRuntimeInt32;
using micro::kAnetRuntimeInt4;
using micro::kAnetRuntimeInt64;
using micro::kAnetRuntimeInt8;
using micro::kAnetRuntimeMemNone;
using micro::kAnetRuntimeMmapRo;
using micro::kAnetRuntimeMultiAxisQuantization;
using micro::kAnetRuntimeNoQuantization;
using micro::kAnetRuntimeNoType;
using micro::kAnetRuntimeOk;
using micro::kAnetRuntimePersistentRo;
using micro::kAnetRuntimeResource;
using micro::kAnetRuntimeString;
using micro::kAnetRuntimeUInt16;
using micro::kAnetRuntimeUInt32;
using micro::kAnetRuntimeUInt4;
using micro::kAnetRuntimeUInt64;
using micro::kAnetRuntimeUInt8;
using micro::kAnetRuntimeVariant;
using micro::MicroContextAllocatePersistentBuffer;
using micro::MicroContextGetEvalTensor;
using micro::MicroContextGetScratchBuffer;
using micro::MicroContextReportOpError;
using micro::MicroContextRequestScratchBufferInArena;
using micro::AnetRuntimeAffineQuantization;
using micro::AnetRuntimeAllocationType;
using micro::AnetRuntimeBFloat16;
using micro::AnetRuntimeBlockwiseQuantization;
using micro::AnetRuntimeComplex128;
using micro::AnetRuntimeComplex64;
using micro::AnetRuntimeContext;
using micro::AnetRuntimeEvalTensor;
using micro::AnetRuntimeFloat16;
using micro::AnetRuntimeFloatArray;
using micro::AnetRuntimeIntArray;
using micro::AnetRuntimeIntArrayEqual;
using micro::AnetRuntimeIntArrayEqualsArray;
using micro::AnetRuntimeIntArrayGetSizeInBytes;
using micro::AnetRuntimeMultiAxisQuantization;
using micro::AnetRuntimeNode;
using micro::AnetRuntimePtrUnion;
using micro::AnetRuntimeQuantization;
using micro::AnetRuntimeQuantizationParams;
using micro::AnetRuntimeQuantizationType;
using micro::AnetRuntimeStatus;
using micro::AnetRuntimeTensor;
using micro::AnetRuntimeType;
using micro::AnetRuntimeTypeGetName;
using micro::AnetRuntimeTypeGetSize;
using micro::AnetRuntimeTypeGetSizeBits;
using micro::ANET_MICRO_RUNTIMEInferenceRegistration;
using micro::ANET_MICRO_RUNTIMERegistration;

}  // namespace anet_runtime

using ::anet_runtime::micro::ANET_MICRO_RUNTIMEInferenceRegistration;
using ::anet_runtime::micro::ANET_MICRO_RUNTIMERegistration;

#if !defined(ANET_MICRO_RUNTIME_NO_GLOBAL_C_ALIASES) &&              \
    !defined(ANET_RUNTIME_CORE_C_C_API_TYPES_H_) && \
    !defined(ANET_RUNTIME_C_C_API_TYPES_H_)
using ::anet_runtime::micro::kAnetRuntimeAbort;
using ::anet_runtime::micro::kAnetRuntimeBFloat16;
using ::anet_runtime::micro::kAnetRuntimeBool;
using ::anet_runtime::micro::kAnetRuntimeComplex128;
using ::anet_runtime::micro::kAnetRuntimeComplex64;
using ::anet_runtime::micro::kAnetRuntimeError;
using ::anet_runtime::micro::kAnetRuntimeFloat16;
using ::anet_runtime::micro::kAnetRuntimeFloat32;
using ::anet_runtime::micro::kAnetRuntimeFloat64;
using ::anet_runtime::micro::kAnetRuntimeFloat8E4M3FN;
using ::anet_runtime::micro::kAnetRuntimeFloat8E5M2;
using ::anet_runtime::micro::kAnetRuntimeInt16;
using ::anet_runtime::micro::kAnetRuntimeInt2;
using ::anet_runtime::micro::kAnetRuntimeInt32;
using ::anet_runtime::micro::kAnetRuntimeInt4;
using ::anet_runtime::micro::kAnetRuntimeInt64;
using ::anet_runtime::micro::kAnetRuntimeInt8;
using ::anet_runtime::micro::kAnetRuntimeNoType;
using ::anet_runtime::micro::kAnetRuntimeOk;
using ::anet_runtime::micro::kAnetRuntimeResource;
using ::anet_runtime::micro::kAnetRuntimeString;
using ::anet_runtime::micro::kAnetRuntimeUInt16;
using ::anet_runtime::micro::kAnetRuntimeUInt32;
using ::anet_runtime::micro::kAnetRuntimeUInt4;
using ::anet_runtime::micro::kAnetRuntimeUInt64;
using ::anet_runtime::micro::kAnetRuntimeUInt8;
using ::anet_runtime::micro::kAnetRuntimeVariant;
using ::anet_runtime::micro::AnetRuntimeQuantizationParams;
using ::anet_runtime::micro::AnetRuntimeStatus;
using ::anet_runtime::micro::AnetRuntimeType;
#endif

#if !defined(ANET_MICRO_RUNTIME_NO_GLOBAL_C_ALIASES) &&         \
    !defined(ANET_RUNTIME_CORE_C_COMMON_H_) && \
    !defined(ANET_RUNTIME_C_COMMON_H_)
using ::anet_runtime::micro::kAnetRuntimeAffineQuantization;
using ::anet_runtime::micro::kAnetRuntimeArenaRw;
using ::anet_runtime::micro::kAnetRuntimeArenaRwPersistent;
using ::anet_runtime::micro::kAnetRuntimeBlockwiseQuantization;
using ::anet_runtime::micro::kAnetRuntimeMemNone;
using ::anet_runtime::micro::kAnetRuntimeMmapRo;
using ::anet_runtime::micro::kAnetRuntimeMultiAxisQuantization;
using ::anet_runtime::micro::kAnetRuntimeNoQuantization;
using ::anet_runtime::micro::kAnetRuntimePersistentRo;
using ::anet_runtime::micro::AnetRuntimeAffineQuantization;
using ::anet_runtime::micro::AnetRuntimeAllocationType;
using ::anet_runtime::micro::AnetRuntimeBFloat16;
using ::anet_runtime::micro::AnetRuntimeBlockwiseQuantization;
using ::anet_runtime::micro::AnetRuntimeComplex128;
using ::anet_runtime::micro::AnetRuntimeComplex64;
using ::anet_runtime::micro::AnetRuntimeContext;
using ::anet_runtime::micro::AnetRuntimeEvalTensor;
using ::anet_runtime::micro::AnetRuntimeFloat16;
using ::anet_runtime::micro::AnetRuntimeFloatArray;
using ::anet_runtime::micro::AnetRuntimeIntArray;
using ::anet_runtime::micro::AnetRuntimeIntArrayEqual;
using ::anet_runtime::micro::AnetRuntimeIntArrayEqualsArray;
using ::anet_runtime::micro::AnetRuntimeIntArrayGetSizeInBytes;
using ::anet_runtime::micro::AnetRuntimeMultiAxisQuantization;
using ::anet_runtime::micro::AnetRuntimeNode;
using ::anet_runtime::micro::AnetRuntimePtrUnion;
using ::anet_runtime::micro::AnetRuntimeQuantization;
using ::anet_runtime::micro::AnetRuntimeQuantizationType;
using ::anet_runtime::micro::AnetRuntimeTensor;
using ::anet_runtime::micro::AnetRuntimeTypeGetName;
#endif
#endif  // __cplusplus

#endif  // ANET_RUNTIME_MICRO_MICRO_COMMON_H_
