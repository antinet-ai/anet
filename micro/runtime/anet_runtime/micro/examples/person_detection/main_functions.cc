#include "anet_runtime/micro/examples/person_detection/main_functions.h"

#include "anet_runtime/micro/examples/person_detection/detection_responder.h"
#include "anet_runtime/micro/examples/person_detection/image_provider.h"
#include "anet_runtime/micro/examples/person_detection/model_settings.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/models/person_detect_model_data.h"
#include "anet_runtime/micro/system_setup.h"

// Globals, used for compatibility with Arduino-style sketches.
namespace {
const anet_runtime::Model* model = nullptr;
anet_runtime::MicroInterpreter* interpreter = nullptr;
AnetRuntimeTensor* input = nullptr;

// In order to use optimized anet_framework lite kernels, a signed int8_t quantized
// model is preferred over the legacy unsigned model format. This means that
// throughout this project, input images must be converted from unisgned to
// signed format. The easiest and quickest way to convert from unsigned to
// signed 8-bit integers is to subtract 128 from the unsigned value to get a
// signed value.

// An area of memory to use for input, output, and intermediate arrays.
constexpr int kTensorArenaSize = 136 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

// The name of this function is important for Arduino compatibility.
void setup() {
  anet_runtime::InitializeTarget();

  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  model = anet_runtime::GetModel(g_person_detect_model_data);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf(
        "Model provided is schema version %d not equal "
        "to supported version %d.",
        model->version(), ANET_RUNTIME_SCHEMA_VERSION);
    return;
  }

  // Pull in only the operation implementations we need.
  // This relies on a complete list of all the ops needed by this graph.

  // NOLINTNEXTLINE(runtime-global-variables)
  static anet_runtime::MicroMutableOpResolver<5> micro_op_resolver;
  micro_op_resolver.AddAveragePool2D(anet_runtime::Register_AVERAGE_POOL_2D_INT8());
  micro_op_resolver.AddConv2D(anet_runtime::Register_CONV_2D_INT8());
  micro_op_resolver.AddDepthwiseConv2D(
      anet_runtime::Register_DEPTHWISE_CONV_2D_INT8());
  micro_op_resolver.AddReshape();
  micro_op_resolver.AddSoftmax(anet_runtime::Register_SOFTMAX_INT8());

  // Build an interpreter to run the model with.
  // NOLINTNEXTLINE(runtime-global-variables)
  static anet_runtime::MicroInterpreter static_interpreter(
      model, micro_op_resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate memory from the tensor_arena for the model's tensors.
  AnetRuntimeStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kAnetRuntimeOk) {
    MicroPrintf("AllocateTensors() failed");
    return;
  }

  // Get information about the memory area to use for the model's input.
  input = interpreter->input(0);
}

// The name of this function is important for Arduino compatibility.
void loop() {
  // Get image from provider.
  if (kAnetRuntimeOk !=
      GetImage(kNumCols, kNumRows, kNumChannels, input->data.int8)) {
    MicroPrintf("Image capture failed.");
  }

  // Run the model on this input and make sure it succeeds.
  if (kAnetRuntimeOk != interpreter->Invoke()) {
    MicroPrintf("Invoke failed.");
  }

  AnetRuntimeTensor* output = interpreter->output(0);

  // Process the inference results.
  int8_t person_score = output->data.uint8[kPersonIndex];
  int8_t no_person_score = output->data.uint8[kNotAPersonIndex];
  RespondToDetection(person_score, no_person_score);
}
