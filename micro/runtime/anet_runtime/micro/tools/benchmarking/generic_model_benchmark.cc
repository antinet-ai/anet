#if !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)
#include <stdio.h>
#include <sys/stat.h>
#include <sys/types.h>
#endif  // !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

#include <array>
#include <cstring>
#include <memory>
#include <random>
#include <type_traits>

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/recording_micro_allocator.h"
#include "anet_runtime/micro/recording_micro_interpreter.h"
#include "anet_runtime/micro/system_setup.h"
#include "anet_runtime/micro/tools/benchmarking/metrics.h"
#include "anet_runtime/micro/tools/benchmarking/op_resolver.h"
#include "anet_runtime/micro/tools/benchmarking/show_meta_data.h"

#if defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)
#if !defined(GENERIC_BENCHMARK_MODEL_HEADER_PATH)
#error "GENERIC_BENCHMARK_MODEL_HEADER_PATH missing from CXXFLAGS"
#endif  // !defined(GENERIC_BENCHMARK_MODEL_HEADER_PATH)
#if !defined(GENERIC_BENCHMARK_MODEL_NAME)
#error "GENERIC_BENCHMARK_MODEL_NAME missing from CXXFLAGS"
#endif  // !defined(GENERIC_BENCHMARK_MODEL_NAME)

#include GENERIC_BENCHMARK_MODEL_HEADER_PATH

#define __MODEL_DATA(x) g_##x##_model_data
#define _MODEL_DATA(x) __MODEL_DATA(x)
#define MODEL_DATA _MODEL_DATA(GENERIC_BENCHMARK_MODEL_NAME)
#define __MODEL_SIZE(x) g_##x##_model_data_size
#define _MODEL_SIZE(x) __MODEL_SIZE(x)
#define MODEL_SIZE _MODEL_SIZE(GENERIC_BENCHMARK_MODEL_NAME)

#endif  // defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

#if defined(GENERIC_BENCHMARK_ALT_MEM_ATTR) && \
    !defined(GENERIC_BENCHMARK_ALT_MEM_SIZE)
#error "GENERIC_BENCHMARK_ALT_MEM_SIZE missing from CXXFLAGS"
#endif  // defined(GENERIC_BENCHMARK_ALT_MEM_ATTR) &&
        // !defined(GENERIC_BENCHMARK_ALT_MEM_SIZE)

#if defined(GENERIC_BENCHMARK_ALT_MEM_SIZE) && \
    !defined(GENERIC_BENCHMARK_ALT_MEM_ATTR)
#error "GENERIC_BENCHMARK_ALT_MEM_ATTR missing from CXXFLAGS"
#endif  // defined(GENERIC_BENCHMARK_ALT_MEM_SIZE) &&
        // !defined(GENERIC_BENCHMARK_ALT_MEM_ATTR)

#if defined(GENERIC_BENCHMARK_ALT_MEM_SIZE) && \
    defined(GENERIC_BENCHMARK_ALT_MEM_ATTR)
#define USE_ALT_DECOMPRESSION_MEM
#endif  // defined(GENERIC_BENCHMARK_ALT_MEM_SIZE) &&
        // defined(GENERIC_BENCHMARK_ALT_MEM_ATTR)

/*
 * Generic model benchmark.  Evaluates runtime performance of a provided
 * model with random inputs.
 */

namespace anet_runtime {
namespace {

using Profiler = ::anet_runtime::MicroProfiler;

// Seed used for the random input. Input data shouldn't affect invocation
// timing so randomness isn't really needed.
constexpr uint32_t kRandomSeed = 0xFB;

#if !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)
constexpr size_t kTensorArenaSize = 3e6;
constexpr size_t kModelSize = 2e6;
#elif defined(GENERIC_BENCHMARK_TENSOR_ARENA_SIZE)
constexpr size_t kTensorArenaSize = GENERIC_BENCHMARK_TENSOR_ARENA_SIZE;
#else
constexpr size_t kTensorArenaSize = 5e6 - MODEL_SIZE;
#endif  // !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

#if defined(USE_ALT_DECOMPRESSION_MEM)
constexpr size_t kAltMemorySize = GENERIC_BENCHMARK_ALT_MEM_SIZE;
alignas(16) GENERIC_BENCHMARK_ALT_MEM_ATTR uint8_t g_alt_memory[kAltMemorySize];
#endif  // defined(USE_ALT_DECOMPRESSION_MEM)

constexpr int kNumResourceVariable = 100;

void SetRandomInput(const uint32_t random_seed,
                    anet_runtime::MicroInterpreter& interpreter) {
  std::mt19937 eng(random_seed);
  std::uniform_int_distribution<uint32_t> dist(0, 255);

  for (size_t i = 0; i < interpreter.inputs_size(); ++i) {
    AnetRuntimeTensor* input = interpreter.input_tensor(i);

    // Pre-populate input tensor with random values.
    int8_t* input_values = anet_runtime::micro::GetTensorData<int8_t>(input);
    for (size_t j = 0; j < input->bytes; ++j) {
      input_values[j] = dist(eng);
    }
  }
}

#if !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

struct FileCloser {
  void operator()(FILE* file) { fclose(file); }
};

bool ReadFile(const char* file_name, void* buffer, size_t buffer_size) {
  std::unique_ptr<FILE, FileCloser> file(fopen(file_name, "rb"));

  const size_t bytes_read =
      fread(buffer, sizeof(char), buffer_size, file.get());
  if (ferror(file.get())) {
    MicroPrintf("Unable to read model file: %d\n", ferror(file.get()));
    return false;
  }
  if (!feof(file.get())) {
    // Note that http://b/297592546 can mean that this error message is
    // confusing.
    MicroPrintf(
        "Model buffer (%d bytes) is too small for the model (%d bytes).\n",
        buffer_size, bytes_read);
    return false;
  }
  if (bytes_read == 0) {
    MicroPrintf("No bytes read from model file.\n");
    return false;
  }

  return true;
}
#endif  // !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

constexpr uint32_t kCrctabLen = 256;
uint32_t crctab[kCrctabLen];

void GenCRC32Table() {
  constexpr uint32_t kPolyN = 0xEDB88320;
  for (size_t index = 0; index < kCrctabLen; index++) {
    crctab[index] = index;
    for (int i = 0; i < 8; i++) {
      if (crctab[index] & 1) {
        crctab[index] = (crctab[index] >> 1) ^ kPolyN;
      } else {
        crctab[index] >>= 1;
      }
    }
  }
}

uint32_t ComputeCRC32(const uint8_t* data, const size_t data_length) {
  uint32_t crc32 = ~0U;

  for (size_t i = 0; i < data_length; i++) {
    // crctab is an array of 256 32-bit constants
    const uint32_t index = (crc32 ^ data[i]) & (kCrctabLen - 1);
    crc32 = (crc32 >> 8) ^ crctab[index];
  }

  // invert all bits of result
  crc32 ^= ~0U;
  return crc32;
}

void ShowOutputCRC32(anet_runtime::MicroInterpreter* interpreter) {
  GenCRC32Table();
  for (size_t i = 0; i < interpreter->outputs_size(); ++i) {
    AnetRuntimeTensor* output = interpreter->output_tensor(i);
    uint8_t* output_values = anet_runtime::micro::GetTensorData<uint8_t>(output);
    uint32_t crc32_value = ComputeCRC32(output_values, output->bytes);
    MicroPrintf("Output CRC32: 0x%X", crc32_value);
  }
}

void ShowInputCRC32(anet_runtime::MicroInterpreter* interpreter) {
  GenCRC32Table();
  for (size_t i = 0; i < interpreter->inputs_size(); ++i) {
    AnetRuntimeTensor* input = interpreter->input_tensor(i);
    uint8_t* input_values = anet_runtime::micro::GetTensorData<uint8_t>(input);
    uint32_t crc32_value = ComputeCRC32(input_values, input->bytes);
    MicroPrintf("Input CRC32: 0x%X", crc32_value);
  }
}

#if defined(GENERIC_BENCHMARK_STREAMING_OUTPUT)
bool IsOutputValid(anet_runtime::MicroInterpreter& interpreter) {
  AnetRuntimeTensor* output =
      interpreter.output_tensor(GENERIC_BENCHMARK_STREAMING_OUTPUT);
  // Streaming models expose a scalar bool output_valid tensor
  if (output != nullptr && output->type == kAnetRuntimeBool &&
      output->bytes == sizeof(bool)) {
    return anet_runtime::micro::GetTensorData<bool>(output)[0];
  }
  return true;
}
#endif  // defined(GENERIC_BENCHMARK_STREAMING_OUTPUT)

int Benchmark(const uint8_t* model_data, anet_runtime::PrettyPrintType print_type) {
  static Profiler profiler;
  static Profiler profiler2;
  AnetRuntimeStatus status;

// use this to keep the application size stable regardless of whether
// compression is being used
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  constexpr bool using_compression = true;
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
  constexpr bool using_compression = false;
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

  uint32_t event_handle = profiler.BeginEvent("anet_runtime::GetModel");
  const anet_runtime::Model* model = anet_runtime::GetModel(model_data);
  profiler.EndEvent(event_handle);

  event_handle = profiler.BeginEvent("anet_runtime::CreateOpResolver");
  AnetMicroRuntimeOpResolver op_resolver;
  status = CreateOpResolver(op_resolver);
  if (status != kAnetRuntimeOk) {
    MicroPrintf("anet_runtime::CreateOpResolver failed");
    return -1;
  }
  profiler.EndEvent(event_handle);

  event_handle = profiler.BeginEvent("anet_runtime::RecordingMicroAllocator::Create");
  anet_runtime::RecordingMicroAllocator* allocator(
      anet_runtime::RecordingMicroAllocator::Create(tensor_arena, kTensorArenaSize));
  profiler.EndEvent(event_handle);
  event_handle = profiler.BeginEvent("anet_runtime::MicroInterpreter instantiation");
  anet_runtime::RecordingMicroInterpreter interpreter(
      model, op_resolver, allocator,
      anet_runtime::MicroResourceVariables::Create(allocator, kNumResourceVariable),
      &profiler);
  profiler.EndEvent(event_handle);

#ifdef USE_ALT_DECOMPRESSION_MEM
  event_handle =
      profiler.BeginEvent("anet_runtime::MicroInterpreter::SetDecompressionMemory");
  anet_runtime::MicroContext::AlternateMemoryRegion alt_memory_region[] = {
      {g_alt_memory, kAltMemorySize}};
  status = interpreter.SetDecompressionMemory(alt_memory_region,
                                              std::size(alt_memory_region));
  if (status != kAnetRuntimeOk) {
    MicroPrintf("anet_runtime::MicroInterpreter::SetDecompressionMemory failed");
    return -1;
  }
  profiler.EndEvent(event_handle);
#endif  // USE_ALT_DECOMPRESSION_MEM

  if (using_compression) {
    MicroPrintf("profiler2 %p", &profiler2);
    status = interpreter.SetAlternateProfiler(&profiler2);
    if (status != kAnetRuntimeOk) {
      MicroPrintf("anet_runtime::MicroInterpreter::SetAlternateProfiler failed");
      return -1;
    }
  }

  event_handle =
      profiler.BeginEvent("anet_runtime::MicroInterpreter::AllocateTensors");
  status = interpreter.AllocateTensors();
  if (status != kAnetRuntimeOk) {
    MicroPrintf("anet_runtime::MicroInterpreter::AllocateTensors failed");
    return -1;
  }
  profiler.EndEvent(event_handle);

  profiler.LogTicksPerTagCsv();
  profiler.ClearEvents();

  MicroPrintf("");  // null MicroPrintf serves as a newline.

  // For streaming models, the interpreter will return kAnetRuntimeAbort if the
  // model does not yet have enough data to make an inference. As such, we
  // need to invoke the interpreter multiple times until we either receive an
  // error or kAnetRuntimeOk. This loop also works for non-streaming models, as
  // they'll just return kAnetRuntimeOk after the first invocation.
  uint32_t seed = kRandomSeed;
  while (true) {
    SetRandomInput(seed++, interpreter);
    ShowInputCRC32(&interpreter);
    MicroPrintf("");  // null MicroPrintf serves as a newline.

    status = interpreter.Invoke();
    if (status != kAnetRuntimeOk) {
      if (static_cast<int>(status) == kAnetRuntimeAbort) {
        continue;
      } else {
        MicroPrintf("Model interpreter invocation failed: %d\n", status);
        return -1;
      }
    }

#if defined(GENERIC_BENCHMARK_STREAMING_OUTPUT)
    const bool is_complete_inference =
        (status == kAnetRuntimeOk) && IsOutputValid(interpreter);
#else
    const bool is_complete_inference = (status == kAnetRuntimeOk);
#endif  // defined(GENERIC_BENCHMARK_STREAMING_OUTPUT)

    if (is_complete_inference) {
      profiler.Log();
      MicroPrintf("");  // null MicroPrintf serves as a newline.
      profiler.LogTicksPerTagCsv();
      MicroPrintf("");  // null MicroPrintf serves as a newline.
    }
    profiler.ClearEvents();

    if (using_compression) {
      if (is_complete_inference) {
        profiler2.Log();
        MicroPrintf("");  // null MicroPrintf serves as a newline.
        profiler2.LogTicksPerTagCsv();
        MicroPrintf("");  // null MicroPrintf serves as a newline.
      }
      profiler2.ClearEvents();
    }

    ShowOutputCRC32(&interpreter);
    MicroPrintf("");  // null MicroPrintf serves as a newline.

    if (is_complete_inference) {
      break;
    }
  }

  LogAllocatorEvents(*allocator, print_type);

  return 0;
}
}  // namespace
}  // namespace anet_runtime

#if !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)
void usage(const char* prog_name) {
  MicroPrintf("usage: %s filename [--csv]", prog_name);
}
#endif  // !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

int main(int argc, char** argv) {
  // Which format should be used to output debug information.
  anet_runtime::PrettyPrintType print_type = anet_runtime::PrettyPrintType::kTable;
  anet_runtime::InitializeTarget();

#if !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)
  if (argc < 2 || argc > 3) {
    usage(argv[0]);
    return -1;
  }
  const char* model_filename = argv[1];

  if (argc == 3) {
    if (std::strcmp(argv[2], "--csv") == 0) {
      print_type = anet_runtime::PrettyPrintType::kCsv;
    } else {
      usage(argv[0]);
      return -1;
    }
  }

  alignas(16) static uint8_t model_data[anet_runtime::kModelSize];

  if (!anet_runtime::ReadFile(model_filename, model_data, anet_runtime::kModelSize)) {
    return -1;
  }
#else
  const uint8_t* model_data = MODEL_DATA;
#endif  // !defined(GENERIC_BENCHMARK_USING_BUILTIN_MODEL)

  MicroPrintf("\nConfigured arena size = %d\n", anet_runtime::kTensorArenaSize);
  anet_runtime::GenericBenchmarkShowMetaData();
  return anet_runtime::Benchmark(model_data, print_type);
}
