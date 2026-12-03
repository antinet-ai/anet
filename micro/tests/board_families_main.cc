// anet_micro_board_families: runs every model family a board holds from signed images built into
// the program, and prints one record per model (specs/0132, F4-5 to F4-8).
//
// Each model is checked against its signature under the device key before any of its bytes are
// read; a model that does not verify is refused and the program goes on to the next. A network
// is loaded into the arena and given its input 100 times; a tree ensemble is given each of its
// rows once for the comparison and its first row 100 times for the timing. The host compares the
// printed outputs with its own (micro/scripts/run-stm32f401-suite).
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include CMSIS_DEVICE_ARM_CORTEX_M_XX_HEADER_FILE

#include "anet_micro.h"
#include "anet_micro_trees.h"
#include "board_families.h"
#include "model_signature.h"
#include "sha256.h"

extern "C" void anet_device_write(const char* text);

namespace {

constexpr size_t kRuns = 100;
constexpr size_t kArenaBytes = 72 * 1024;
constexpr size_t kLargestTreeOutputs = 16;
constexpr size_t kLargestTreeFeatures = 64;

alignas(16) uint8_t arena[kArenaBytes];
uint32_t run_microseconds[kRuns];

// The C library's stdio takes its buffers from the heap, which the device image forbids, so
// every line is formatted into this buffer and written straight to the console.
void Print(const char* format, ...) __attribute__((format(printf, 1, 2)));
void Print(const char* format, ...) {
  static char line[512];
  va_list arguments;
  va_start(arguments, format);
  std::vsnprintf(line, sizeof(line), format, arguments);
  va_end(arguments);
  anet_device_write(line);
}

void StartTheCycleCounter() {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

uint32_t CyclesNow() { return DWT->CYCCNT; }

uint32_t MicrosecondsSince(uint32_t start_cycles) {
  // Unsigned subtraction stays correct across one wrap of the 32-bit counter (51 s at 84 MHz).
  return (CyclesNow() - start_cycles) / (ANET_MICRO_CORE_CLOCK_HZ / 1000000u);
}

void SortAscending(uint32_t* values, size_t count) {
  for (size_t next = 1; next < count; ++next) {
    const uint32_t value = values[next];
    size_t position = next;
    while (position > 0 && values[position - 1] > value) {
      values[position] = values[position - 1];
      --position;
    }
    values[position] = value;
  }
}

void PrintHex(const uint8_t* bytes, size_t size) {
  static const char kDigits[] = "0123456789abcdef";
  char pair[3] = {0, 0, 0};
  for (size_t index = 0; index < size; ++index) {
    pair[0] = kDigits[bytes[index] >> 4];
    pair[1] = kDigits[bytes[index] & 0xFu];
    anet_device_write(pair);
  }
}

void PrintRecordStart(const BoardFamilyModel& family, const char* precision,
                      const anet_micro_digest& digest, size_t arena_bytes,
                      uint32_t verify_and_load_microseconds) {
  Print("record {\"target\":\"%s\",\"kernels\":\"%s\",\"model\":\"%s\",\"precision\":\"%s\","
        "\"sha256\":\"",
        ANET_MICRO_TARGET_NAME, ANET_MICRO_KERNEL_LIBRARY, family.name, precision);
  PrintHex(digest.bytes, sizeof(digest.bytes));
  Print("\",\"size\":%u,\"arena\":%u,\"verify_and_load_us\":%lu,",
        static_cast<unsigned int>(family.model_size), static_cast<unsigned int>(arena_bytes),
        static_cast<unsigned long>(verify_and_load_microseconds));
}

void PrintTimes() {
  SortAscending(run_microseconds, kRuns);
  Print("\"median_us\":%lu,\"worst_us\":%lu,", static_cast<unsigned long>(run_microseconds[kRuns / 2]),
        static_cast<unsigned long>(run_microseconds[kRuns - 1]));
}

const char* PrecisionOf(anet_micro_type type) {
  switch (type) {
    case ANET_MICRO_TYPE_INT8:
      return "int8";
    case ANET_MICRO_TYPE_UINT8:
      return "uint8";
    case ANET_MICRO_TYPE_INT16:
      return "int16";
    case ANET_MICRO_TYPE_FLOAT32:
      return "f32";
    default:
      return "other";
  }
}

bool Failed(const char* name, const char* step, int status) {
  Print("failed %s: %s returned %d\n", name, step, status);
  return false;
}

bool WriteInputs(anet_micro_model* model, const BoardFamilyModel& family, size_t input_count) {
  size_t offset = 0;
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(model, index, &info) != ANET_MICRO_OK ||
        offset + info.byte_size > family.input_size) {
      return false;
    }
    if (anet_micro_write_input(model, index, info.type, family.input + offset, info.byte_size) !=
        ANET_MICRO_OK) {
      return false;
    }
    offset += info.byte_size;
  }
  return offset == family.input_size;
}

bool RunNetwork(const BoardFamilyModel& family, uint32_t verify_start_cycles) {
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  const anet_micro_status loaded =
      anet_micro_load(family.model, family.model_size, arena, kArenaBytes, &model, &failure);
  if (loaded != ANET_MICRO_OK) {
    Print("failed %s: the load returned %d, %u more arena bytes needed\n", family.name, loaded,
          static_cast<unsigned int>(failure.missing_arena_bytes));
    return false;
  }
  const uint32_t verify_and_load_microseconds = MicrosecondsSince(verify_start_cycles);
  size_t arena_bytes = 0;
  size_t input_count = 0;
  size_t output_count = 0;
  anet_micro_tensor_info first_input;
  anet_micro_digest digest;
  if (anet_micro_arena_used_bytes(model, &arena_bytes) != ANET_MICRO_OK ||
      anet_micro_input_count(model, &input_count) != ANET_MICRO_OK ||
      anet_micro_output_count(model, &output_count) != ANET_MICRO_OK ||
      anet_micro_input_info(model, 0, &first_input) != ANET_MICRO_OK ||
      anet_micro_model_digest(model, &digest) != ANET_MICRO_OK) {
    return Failed(family.name, "reading the model", -1);
  }
  // Each run is given the input afresh; the outputs printed are the first run's, after a fresh
  // load, which is what the host's single run computes.
  static uint8_t first_outputs[1024];
  size_t first_outputs_size = 0;
  for (size_t run = 0; run < kRuns; ++run) {
    if (!WriteInputs(model, family, input_count)) {
      return Failed(family.name, "writing the input", -1);
    }
    const uint32_t start = CyclesNow();
    const anet_micro_status invoked = anet_micro_invoke(model, &digest);
    run_microseconds[run] = MicrosecondsSince(start);
    if (invoked != ANET_MICRO_OK) {
      return Failed(family.name, "the run", invoked);
    }
    if (run == 0) {
      for (size_t index = 0; index < output_count; ++index) {
        anet_micro_tensor_info info;
        if (anet_micro_output_info(model, index, &info) != ANET_MICRO_OK ||
            first_outputs_size + info.byte_size > sizeof(first_outputs) ||
            anet_micro_read_output(model, index, info.type, first_outputs + first_outputs_size,
                                   info.byte_size) != ANET_MICRO_OK) {
          return Failed(family.name, "reading an output", -1);
        }
        first_outputs_size += info.byte_size;
      }
    }
  }
  PrintRecordStart(family, PrecisionOf(first_input.type), digest, arena_bytes,
                   verify_and_load_microseconds);
  PrintTimes();
  Print("\"outputs\":[");
  size_t offset = 0;
  for (size_t index = 0; index < output_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_output_info(model, index, &info) != ANET_MICRO_OK) {
      return Failed(family.name, "reading an output", -1);
    }
    Print("%s{\"type\":%d,\"hex\":\"", index == 0 ? "" : ",", static_cast<int>(info.type));
    PrintHex(first_outputs + offset, info.byte_size);
    Print("\"}");
    offset += info.byte_size;
  }
  Print("]}\n");
  return anet_micro_unload(model) == ANET_MICRO_OK;
}

template <typename Element>
anet_micro_trees_status PredictRow(const anet_micro_trees_model& model, const uint8_t* row_bytes,
                                   Element* outputs, Element* raw_sums) {
  Element row[kLargestTreeFeatures];
  std::memcpy(row, row_bytes, model.feature_count * sizeof(Element));
  const size_t output_count = anet_micro_trees_output_count(&model);
  if constexpr (sizeof(Element) == 4) {
    return anet_micro_trees_predict_f32(&model, row, model.feature_count, outputs, output_count,
                                        raw_sums);
  } else {
    return anet_micro_trees_predict_f64(&model, row, model.feature_count, outputs, output_count,
                                        raw_sums);
  }
}

template <typename Element>
bool RunTreesOf(const BoardFamilyModel& family, const anet_micro_trees_model& model,
                const anet_micro_digest& digest, uint32_t verify_and_load_microseconds) {
  const size_t output_count = anet_micro_trees_output_count(&model);
  const size_t row_bytes = model.feature_count * sizeof(Element);
  if (model.feature_count > kLargestTreeFeatures || output_count > kLargestTreeOutputs ||
      row_bytes == 0 || family.input_size % row_bytes != 0) {
    return Failed(family.name, "matching the rows to the model", -1);
  }
  Element outputs[kLargestTreeOutputs];
  Element raw_sums[kLargestTreeOutputs];
  for (size_t run = 0; run < kRuns; ++run) {
    const uint32_t start = CyclesNow();
    const anet_micro_trees_status predicted = PredictRow(model, family.input, outputs, raw_sums);
    run_microseconds[run] = MicrosecondsSince(start);
    if (predicted != ANET_MICRO_TREES_OK) {
      return Failed(family.name, "the run", predicted);
    }
  }
  PrintRecordStart(family, sizeof(Element) == 4 ? "f32" : "f64", digest, 0,
                   verify_and_load_microseconds);
  PrintTimes();
  Print("\"rows\":[");
  const size_t row_count = family.input_size / row_bytes;
  for (size_t row = 0; row < row_count; ++row) {
    const anet_micro_trees_status predicted =
        PredictRow(model, family.input + row * row_bytes, outputs, raw_sums);
    if (predicted != ANET_MICRO_TREES_OK) {
      return Failed(family.name, "a row", predicted);
    }
    Print("%s{\"raw\":\"", row == 0 ? "" : ",");
    PrintHex(reinterpret_cast<const uint8_t*>(raw_sums), output_count * sizeof(Element));
    Print("\",\"out\":\"");
    PrintHex(reinterpret_cast<const uint8_t*>(outputs), output_count * sizeof(Element));
    Print("\"}");
  }
  Print("]}\n");
  return true;
}

bool RunTrees(const BoardFamilyModel& family, uint32_t verify_start_cycles) {
  anet_micro_trees_model model;
  const char* reason = nullptr;
  const anet_micro_trees_status loaded =
      anet_micro_trees_load(family.model, family.model_size, &model, &reason);
  if (loaded != ANET_MICRO_TREES_OK) {
    Print("failed %s: the load refused the file: %s\n", family.name,
          reason == nullptr ? "no reason given" : reason);
    return false;
  }
  const uint32_t verify_and_load_microseconds = MicrosecondsSince(verify_start_cycles);
  // The runtime digests the networks it loads; a tree file's digest is computed here so that
  // every record names the bytes it ran the same way.
  anet_micro_digest digest;
  anet_micro::Sha256(family.model, family.model_size, digest.bytes);
  if (model.element_bits == 32) {
    return RunTreesOf<float>(family, model, digest, verify_and_load_microseconds);
  }
  if (model.element_bits == 64) {
    return RunTreesOf<double>(family, model, digest, verify_and_load_microseconds);
  }
  return Failed(family.name, "reading the element size", static_cast<int>(model.element_bits));
}

}  // namespace

int main() {
  StartTheCycleCounter();
  size_t answered = 0;
  size_t refused = 0;
  size_t failed = 0;
  for (size_t index = 0; index < kBoardFamilyModelCount; ++index) {
    const BoardFamilyModel& family = kBoardFamilyModels[index];
    const uint32_t verify_start_cycles = CyclesNow();
    anet_micro_verified_model verified;
    const anet_micro_signature_status signature =
        anet_micro_verify_model(family.model, family.model_size, family.signature,
                                anet_board_family_device_key, &verified);
    if (signature != ANET_MICRO_SIGNATURE_OK) {
      Print("refused %s: %s\n", family.name, anet_micro_signature_status_name(signature));
      ++refused;
      continue;
    }
    const bool ran = family.kind == BoardFamilyKind::kTrees ? RunTrees(family, verify_start_cycles)
                                                            : RunNetwork(family, verify_start_cycles);
    if (ran && anet_micro_still_verified(&verified) == ANET_MICRO_SIGNATURE_OK) {
      ++answered;
    } else {
      ++failed;
    }
  }
  Print("%u models answered, %u refused, %u failed\n", static_cast<unsigned int>(answered),
        static_cast<unsigned int>(refused), static_cast<unsigned int>(failed));
  return failed == 0 ? 0 : 1;
}
