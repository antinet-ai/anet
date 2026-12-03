#include "chat_diagnostics.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "anet_esp_require.h"
#include "anet_chat_dual.h"
#include "anet_chat_kernels.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#define CACHE_LINE_BYTES 64
#define READ_PASSES 3
#define TIMED_STEPS 3
#define DIAGNOSTIC_TOKEN 1
#define MAX_MATRICES (ANET_CHAT_MAX_LAYERS * EL_N + 1)
#define READER_STACK_BYTES 4096
#define SELF_TEST_MAX_COLUMNS 1024
#define SELF_TEST_MAX_ROWS 67

typedef struct {
  const uint8_t* start;
  size_t bytes;
} Matrix;

typedef struct {
  Matrix items[MAX_MATRICES];
  int count;
  size_t bytes;
} MatrixSet;

typedef enum { WHOLE, FIRST_HALF, SECOND_HALF } ReadPart;

static MatrixSet psram_matrices;
static MatrixSet flash_matrices;

static struct {
  const MatrixSet* set;
  SemaphoreHandle_t go;
  SemaphoreHandle_t done;
  volatile uint32_t sink;
} reader;

static const anet_chat_tensor* lm_head;
static int64_t matvec_us;
static int64_t lm_head_us;
static int64_t table_us;

static size_t MatrixBytes(const anet_chat_tensor* tensor) {
  if (tensor->type == ANET_CHAT_F32) {
    return (size_t)tensor->rows * (size_t)tensor->cols * sizeof(float);
  }
  return (size_t)tensor->rows * tensor->row_bytes;
}

static void AddMatrix(const anet_chat_tensor* tensor, const anet_chat_boot_info* staging) {
  const uint8_t* arena_end = staging->arena + staging->arena_bytes;
  const int staged = tensor->data >= staging->arena && tensor->data < arena_end;
  MatrixSet* set = staged ? &psram_matrices : &flash_matrices;
  const size_t bytes = MatrixBytes(tensor);
  set->items[set->count].start = tensor->data;
  set->items[set->count].bytes = bytes;
  set->count++;
  set->bytes += bytes;
}

// The matrices one decoder step reads: every layer's seven weight matrices and the tied LM head.
static void CollectMatrices(const anet_chat_model* model, const anet_chat_boot_info* staging) {
  for (int layer = 0; layer < model->h.n_layers; layer++) {
    for (int slot = 0; slot < EL_N; slot++) {
      if (slot == EL_ATTN_NORM || slot == EL_FFN_NORM) {
        continue;
      }
      AddMatrix(&model->layer[layer][slot], staging);
    }
  }
  AddMatrix(&model->embed, staging);
}

// One 32-bit load per cache line is enough to pull every line of the range through the cache, so
// this is the fastest any kernel can read the same bytes.
static uint32_t ReadEveryLine(const uint8_t* start, size_t bytes) {
  uint32_t sum = 0;
  for (size_t offset = 0; offset < bytes; offset += CACHE_LINE_BYTES) {
    sum += *(const volatile uint32_t*)(const void*)(start + offset);
  }
  return sum;
}

// The two halves split each matrix as the dual-core matvec splits its rows.
static uint32_t ReadSet(const MatrixSet* set, ReadPart part) {
  uint32_t sum = 0;
  for (int index = 0; index < set->count; index++) {
    const Matrix* matrix = &set->items[index];
    const size_t middle = (matrix->bytes / 2) & ~(size_t)(CACHE_LINE_BYTES - 1);
    if (part == WHOLE) {
      sum += ReadEveryLine(matrix->start, matrix->bytes);
    } else if (part == FIRST_HALF) {
      sum += ReadEveryLine(matrix->start, middle);
    } else {
      sum += ReadEveryLine(matrix->start + middle, matrix->bytes - middle);
    }
  }
  return sum;
}

static void ReaderTask(void* unused) {
  (void)unused;
  for (;;) {
    xSemaphoreTake(reader.go, portMAX_DELAY);
    reader.sink += ReadSet(reader.set, SECOND_HALF);
    xSemaphoreGive(reader.done);
  }
}

static void StartReader(void) {
  reader.go = xSemaphoreCreateBinary();
  reader.done = xSemaphoreCreateBinary();
  if (reader.go == NULL || reader.done == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
  const BaseType_t created = xTaskCreatePinnedToCore(ReaderTask, "anet_chat_diag", READER_STACK_BYTES,
                                                     NULL, configMAX_PRIORITIES - 2, NULL, 1);
  if (created != pdPASS) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
}

// Best of READ_PASSES, in bytes per second: each pass reads far more than the 64 KiB data cache
// holds, so no pass starts with the set already cached.
static uint64_t ReadRate(const MatrixSet* set, int two_cores) {
  int64_t best_us = INT64_MAX;
  for (int pass = 0; pass < READ_PASSES; pass++) {
    const int64_t started = esp_timer_get_time();
    if (two_cores) {
      reader.set = set;
      xSemaphoreGive(reader.go);
      reader.sink += ReadSet(set, FIRST_HALF);
      xSemaphoreTake(reader.done, portMAX_DELAY);
    } else {
      reader.sink += ReadSet(set, WHOLE);
    }
    const int64_t elapsed = esp_timer_get_time() - started;
    if (elapsed < best_us) {
      best_us = elapsed;
    }
  }
  return (uint64_t)set->bytes * 1000000u / (uint64_t)best_us;
}

static void TimedMatvec(const anet_chat_tensor* weights, const anet_chat_act* activations,
                        float* out) {
  const int64_t started = esp_timer_get_time();
  anet_chat_matvec_dual(weights, activations, out);
  const int64_t elapsed = esp_timer_get_time() - started;
  if (weights == lm_head) {
    lm_head_us += elapsed;
  } else {
    matvec_us += elapsed;
  }
}

static void TimedTable(anet_chat_act* activations, int type) {
  const int64_t started = esp_timer_get_time();
  anet_chat_lut_dual(activations, type);
  table_us += esp_timer_get_time() - started;
}

static uint32_t random_state = 0x2545F491u;

static uint32_t NextRandom(void) {
  random_state ^= random_state << 13;
  random_state ^= random_state >> 17;
  random_state ^= random_state << 5;
  return random_state;
}

static void* TakeAligned(size_t bytes) {
  void* buffer = heap_caps_aligned_alloc(64, (bytes + 63) / 64 * 64, MALLOC_CAP_8BIT);
  if (buffer == NULL) {
    ANET_ESP_REQUIRE(ESP_ERR_NO_MEM);
  }
  return buffer;
}

// SMV-3 and SMV-4 on the chip: random Q2 matrices of every width the pack allows up to 1024
// columns, through the kernel the loader would pick (SIMD for whole 16-byte rows, the table
// otherwise), on one core and split over both, each output compared bit for bit with
// anet_chat_matvec_naive. Returns the number of mismatching rows.
static int RunKernelSelfTest(void) {
  static const int kRowCounts[] = {1, 2, 3, 5, 17, SELF_TEST_MAX_ROWS};
  const uint32_t max_row_bytes = SELF_TEST_MAX_COLUMNS / 4;
  uint8_t* data = TakeAligned((size_t)SELF_TEST_MAX_ROWS * max_row_bytes);
  float* scale = TakeAligned((size_t)SELF_TEST_MAX_ROWS * sizeof(float));
  int8_t* q = TakeAligned((size_t)anet_chat_pad20(SELF_TEST_MAX_COLUMNS));
  int8_t* planes = TakeAligned(anet_chat_planes_bytes(SELF_TEST_MAX_COLUMNS));
  int16_t* table = TakeAligned(anet_chat_lut_q2_bytes(SELF_TEST_MAX_COLUMNS));
  float* expected = TakeAligned((size_t)SELF_TEST_MAX_ROWS * sizeof(float));
  float* one_core = TakeAligned((size_t)SELF_TEST_MAX_ROWS * sizeof(float));
  float* two_cores = TakeAligned((size_t)SELF_TEST_MAX_ROWS * sizeof(float));
  int matrices = 0;
  int simd_matrices = 0;
  int mismatches = 0;
  for (int columns = 16; columns <= SELF_TEST_MAX_COLUMNS; columns += 16) {
    for (size_t count = 0; count < sizeof kRowCounts / sizeof kRowCounts[0]; count++) {
      const int rows = kRowCounts[count];
      const uint32_t row_bytes = anet_chat_q2_row_bytes(columns);
      for (size_t i = 0; i < (size_t)rows * row_bytes; i++) {
        data[i] = (uint8_t)NextRandom();
      }
      for (int i = 0; i < rows; i++) {
        scale[i] = (float)(NextRandom() % 1000 + 1) / 4096.0f;
      }
      const anet_chat_tensor tensor = {ANET_CHAT_Q2, rows, columns, columns, row_bytes, data, scale,
                                       anet_chat_q2_simd_eligible(ANET_CHAT_Q2, row_bytes)};
      for (int i = 0; i < columns; i++) {
        q[i] = (int8_t)(NextRandom() & 0xFF);
      }
      q[0] = -128;
      q[columns - 1] = 127;
      anet_chat_act act;
      memset(&act, 0, sizeof act);
      act.n = columns;
      act.n_pad = anet_chat_pad20(columns);
      act.scale = 0.0123f;
      act.q = q;
      act.lut = table;
      act.planes = planes;
      anet_chat_act_build_lut_q2(&act);
      anet_chat_act_build_planes(&act);
      anet_chat_matvec_naive(&tensor, &act, expected, 0, rows);
      anet_chat_matvec(&tensor, &act, one_core, 0, rows);
      anet_chat_matvec_dual(&tensor, &act, two_cores);
      for (int row = 0; row < rows; row++) {
        if (memcmp(&one_core[row], &expected[row], sizeof(float)) != 0 ||
            memcmp(&two_cores[row], &expected[row], sizeof(float)) != 0) {
          mismatches++;
        }
      }
      matrices++;
      simd_matrices += tensor.simd;
    }
  }
  printf("anet-diag self_test_matrices %d\n", matrices);
  printf("anet-diag self_test_simd_matrices %d\n", simd_matrices);
  printf("anet-diag self_test_mismatched_rows %d\n", mismatches);
  heap_caps_free(data);
  heap_caps_free(scale);
  heap_caps_free(q);
  heap_caps_free(planes);
  heap_caps_free(table);
  heap_caps_free(expected);
  heap_caps_free(one_core);
  heap_caps_free(two_cores);
  return mismatches;
}

static void PrintHundredths(const char* name, uint64_t hundredths) {
  printf("anet-diag %s %" PRIu64 ".%02" PRIu64 "\n", name, hundredths / 100, hundredths % 100);
}

void anet_chat_diagnostics_run(const anet_chat_model* model, anet_chat_state* state,
                               const anet_chat_boot_info* staging) {
  CollectMatrices(model, staging);
  StartReader();
  printf("anet-diag q2_table_bytes %u\n", (unsigned)model->lut_bytes);
  printf("anet-diag simd_planes_bytes %u\n", (unsigned)model->planes_bytes);
  printf("anet-diag internal_block_bytes %u\n", (unsigned)staging->in_bytes);
  printf("anet-diag internal_free_bytes %u\n",
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  printf("anet-diag psram_matrix_bytes %u\n", (unsigned)psram_matrices.bytes);
  printf("anet-diag flash_matrix_bytes %u\n", (unsigned)flash_matrices.bytes);

  const uint64_t psram_one_core = ReadRate(&psram_matrices, 0);
  const uint64_t psram_two_cores = ReadRate(&psram_matrices, 1);
  const uint64_t flash_one_core = flash_matrices.bytes > 0 ? ReadRate(&flash_matrices, 0) : 0;
  const uint64_t flash_two_cores = flash_matrices.bytes > 0 ? ReadRate(&flash_matrices, 1) : 0;
  printf("anet-diag psram_read_bytes_per_s_one_core %" PRIu64 "\n", psram_one_core);
  printf("anet-diag psram_read_bytes_per_s_two_cores %" PRIu64 "\n", psram_two_cores);
  printf("anet-diag flash_read_bytes_per_s_one_core %" PRIu64 "\n", flash_one_core);
  printf("anet-diag flash_read_bytes_per_s_two_cores %" PRIu64 "\n", flash_two_cores);

  uint64_t read_us_per_token = (uint64_t)psram_matrices.bytes * 1000000u / psram_two_cores;
  if (flash_matrices.bytes > 0) {
    read_us_per_token += (uint64_t)flash_matrices.bytes * 1000000u / flash_two_cores;
  }
  printf("anet-diag read_us_per_token %" PRIu64 "\n", read_us_per_token);
  PrintHundredths("read_ceiling_tokens_per_s", 100000000u / read_us_per_token);

  void (*const saved_matvec)(const anet_chat_tensor*, const anet_chat_act*, float*) =
      anet_chat_matvec_hook;
  void (*const saved_table)(anet_chat_act*, int) = anet_chat_lut_hook;
  lm_head = &model->embed;
  anet_chat_matvec_hook = TimedMatvec;
  anet_chat_lut_hook = TimedTable;
  int64_t step_us = 0;
  int failed = 0;
  for (int position = 0; position < TIMED_STEPS; position++) {
    const int64_t started = esp_timer_get_time();
    const int result = anet_chat_forward(model, state, DIAGNOSTIC_TOKEN, position);
    step_us += esp_timer_get_time() - started;
    if (result != 0) {
      printf("anet-diag forward_failed %d at position %d\n", result, position);
      failed = 1;
      break;
    }
  }
  anet_chat_matvec_hook = saved_matvec;
  anet_chat_lut_hook = saved_table;

  if (!failed) {
    const int64_t other_us = step_us - matvec_us - lm_head_us - table_us;
    printf("anet-diag step_us %" PRId64 "\n", step_us / TIMED_STEPS);
    printf("anet-diag layer_matvec_us %" PRId64 "\n", matvec_us / TIMED_STEPS);
    printf("anet-diag lm_head_us %" PRId64 "\n", lm_head_us / TIMED_STEPS);
    printf("anet-diag table_build_us %" PRId64 "\n", table_us / TIMED_STEPS);
    printf("anet-diag other_us %" PRId64 "\n", other_us / TIMED_STEPS);
    PrintHundredths("step_tokens_per_s", 100000000u * TIMED_STEPS / (uint64_t)step_us);
    const uint64_t kernel_us = (uint64_t)(matvec_us + lm_head_us) / TIMED_STEPS;
    printf("anet-diag matvec_bytes_per_s %" PRIu64 "\n",
           (uint64_t)(psram_matrices.bytes + flash_matrices.bytes) * 1000000u / kernel_us);
  }
  if (RunKernelSelfTest() != 0) {
    failed = 1;
  }
  printf("__ANET_MICRO_RUNTIME_EXIT_CODE=%d__\n", failed);
  fflush(stdout);
}
