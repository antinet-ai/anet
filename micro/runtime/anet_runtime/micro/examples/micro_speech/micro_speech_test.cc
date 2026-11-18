#include <algorithm>
#include <cstdint>
#include <iterator>

#include "anet_runtime/micro/examples/micro_speech/micro_model_settings.h"
#include "anet_runtime/micro/examples/micro_speech/models/audio_preprocessor_int8_model_data.h"
#include "anet_runtime/micro/examples/micro_speech/models/micro_speech_quantized_model_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/no_1000ms_audio_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/no_30ms_audio_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/noise_1000ms_audio_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/silence_1000ms_audio_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/yes_1000ms_audio_data.h"
#include "anet_runtime/micro/examples/micro_speech/testdata/yes_30ms_audio_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace {

// Arena size is a guesstimate, followed by use of
// MicroInterpreter::arena_used_bytes() on both the AudioPreprocessor and
// MicroSpeech models and using the larger of the two results.
constexpr size_t kArenaSize = 28600;  // xtensa p6
alignas(16) uint8_t g_arena[kArenaSize];

using Features = int8_t[kFeatureCount][kFeatureSize];
Features g_features;

constexpr int kAudioSampleDurationCount =
    kFeatureDurationMs * kAudioSampleFrequency / 1000;
constexpr int kAudioSampleStrideCount =
    kFeatureStrideMs * kAudioSampleFrequency / 1000;

using MicroSpeechOpResolver = anet_runtime::MicroMutableOpResolver<4>;
using AudioPreprocessorOpResolver = anet_runtime::MicroMutableOpResolver<18>;

AnetRuntimeStatus RegisterOps(MicroSpeechOpResolver& op_resolver) {
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReshape());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFullyConnected());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDepthwiseConv2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSoftmax());
  return kAnetRuntimeOk;
}

AnetRuntimeStatus RegisterOps(AudioPreprocessorOpResolver& op_resolver) {
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReshape());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCast());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddStridedSlice());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddConcatenation());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMul());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAdd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDiv());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMinimum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMaximum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddWindow());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFftAutoScale());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRfft());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddEnergy());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBank());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankSquareRoot());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankSpectralSubtraction());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPCAN());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankLog());
  return kAnetRuntimeOk;
}

AnetRuntimeStatus LoadMicroSpeechModelAndPerformInference(
    const Features& features, const char* expected_label) {
  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  const anet_runtime::Model* model =
      anet_runtime::GetModel(g_micro_speech_quantized_model_data);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf("Model version mismatch!");
    return kAnetRuntimeError;
  }

  MicroSpeechOpResolver op_resolver;
  ANET_RUNTIME_ENSURE_STATUS(RegisterOps(op_resolver));

  anet_runtime::MicroInterpreter interpreter(model, op_resolver, g_arena, kArenaSize);

  ANET_RUNTIME_ENSURE_STATUS(interpreter.AllocateTensors());

  MicroPrintf("MicroSpeech model arena size = %u",
              interpreter.arena_used_bytes());

  AnetRuntimeTensor* input = interpreter.input(0);
  if (input == nullptr) {
    MicroPrintf("Input tensor is null!");
    return kAnetRuntimeError;
  }

  // check input shape is compatible with our feature data size
  if (kFeatureElementCount != input->dims->data[input->dims->size - 1]) {
    MicroPrintf("Feature element count mismatch!");
    return kAnetRuntimeError;
  }

  AnetRuntimeTensor* output = interpreter.output(0);
  if (output == nullptr) {
    MicroPrintf("Output tensor is null!");
    return kAnetRuntimeError;
  }
  // check output shape is compatible with our number of prediction categories
  if (kCategoryCount != output->dims->data[output->dims->size - 1]) {
    MicroPrintf("Category count mismatch!");
    return kAnetRuntimeError;
  }

  float output_scale = output->params.scale;
  int output_zero_point = output->params.zero_point;

  std::copy_n(&features[0][0], kFeatureElementCount,
              anet_runtime::micro::GetTensorData<int8_t>(input));
  ANET_RUNTIME_ENSURE_STATUS(interpreter.Invoke());

  // Dequantize output values
  float category_predictions[kCategoryCount];
  MicroPrintf("MicroSpeech category predictions for <%s>", expected_label);
  for (int i = 0; i < kCategoryCount; i++) {
    category_predictions[i] =
        (anet_runtime::micro::GetTensorData<int8_t>(output)[i] - output_zero_point) *
        output_scale;
    MicroPrintf("  %.4f %s", static_cast<double>(category_predictions[i]),
                kCategoryLabels[i]);
  }
  int prediction_index =
      std::distance(std::begin(category_predictions),
                    std::max_element(std::begin(category_predictions),
                                     std::end(category_predictions)));
  if (strcmp(expected_label, kCategoryLabels[prediction_index]) != 0) {
    MicroPrintf("Expected label mismatch!");
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus GenerateSingleFeature(const int16_t* audio_data,
                                   const int audio_data_size,
                                   int8_t* feature_output,
                                   anet_runtime::MicroInterpreter* interpreter) {
  AnetRuntimeTensor* input = interpreter->input(0);
  if (input == nullptr) {
    MicroPrintf("Input tensor is null in GenerateSingleFeature!");
    return kAnetRuntimeError;
  }
  // check input shape is compatible with our audio sample size
  if (kAudioSampleDurationCount != audio_data_size) {
    MicroPrintf("Audio data size mismatch!");
    return kAnetRuntimeError;
  }
  if (kAudioSampleDurationCount != input->dims->data[input->dims->size - 1]) {
    MicroPrintf("Input dims mismatch!");
    return kAnetRuntimeError;
  }

  AnetRuntimeTensor* output = interpreter->output(0);
  if (output == nullptr) {
    MicroPrintf("Output tensor is null in GenerateSingleFeature!");
    return kAnetRuntimeError;
  }
  // check output shape is compatible with our feature size
  if (kFeatureSize != output->dims->data[output->dims->size - 1]) {
    MicroPrintf("Feature size mismatch!");
    return kAnetRuntimeError;
  }

  std::copy_n(audio_data, audio_data_size,
              anet_runtime::micro::GetTensorData<int16_t>(input));
  ANET_RUNTIME_ENSURE_STATUS(interpreter->Invoke());
  std::copy_n(anet_runtime::micro::GetTensorData<int8_t>(output), kFeatureSize,
              feature_output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus GenerateFeatures(const int16_t* audio_data,
                              const size_t audio_data_size,
                              Features* features_output) {
  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  const anet_runtime::Model* model =
      anet_runtime::GetModel(g_audio_preprocessor_int8_model_data);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf("Model version mismatch in GenerateFeatures!");
    return kAnetRuntimeError;
  }

  AudioPreprocessorOpResolver op_resolver;
  ANET_RUNTIME_ENSURE_STATUS(RegisterOps(op_resolver));

  anet_runtime::MicroInterpreter interpreter(model, op_resolver, g_arena, kArenaSize);

  ANET_RUNTIME_ENSURE_STATUS(interpreter.AllocateTensors());

  MicroPrintf("AudioPreprocessor model arena size = %u",
              interpreter.arena_used_bytes());

  size_t remaining_samples = audio_data_size;
  size_t feature_index = 0;
  while (remaining_samples >= kAudioSampleDurationCount &&
         feature_index < kFeatureCount) {
    ANET_RUNTIME_ENSURE_STATUS(
        GenerateSingleFeature(audio_data, kAudioSampleDurationCount,
                              (*features_output)[feature_index], &interpreter));
    feature_index++;
    audio_data += kAudioSampleStrideCount;
    remaining_samples -= kAudioSampleStrideCount;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus TestAudioSample(const char* label, const int16_t* audio_data,
                             const size_t audio_data_size) {
  ANET_RUNTIME_ENSURE_STATUS(
      GenerateFeatures(audio_data, audio_data_size, &g_features));
  ANET_RUNTIME_ENSURE_STATUS(
      LoadMicroSpeechModelAndPerformInference(g_features, label));
  return kAnetRuntimeOk;
}

}  // namespace

TEST(MicroSpeechTest, NoFeatureTest) {
  int8_t expected_feature[kFeatureSize] = {
      126, 103, 124, 102, 124, 102, 123, 100, 118, 97, 118, 100, 118, 98,
      121, 100, 121, 98,  117, 91,  96,  74,  54,  87, 100, 87,  109, 92,
      91,  80,  64,  55,  83,  74,  74,  78,  114, 95, 101, 81,
  };

  ASSERT_EQ(GenerateFeatures(g_no_30ms_audio_data, g_no_30ms_audio_data_size,
                             &g_features),
            kAnetRuntimeOk);
  for (size_t i = 0; i < kFeatureSize; i++) {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
    // FFT optimization for the Xtensa HiFi architecture may result in slightly
    // different output.
    EXPECT_NEAR(g_features[0][i], expected_feature[i], 16);
#else
    EXPECT_EQ(g_features[0][i], expected_feature[i]);
#endif
  }
}

TEST(MicroSpeechTest, YesFeatureTest) {
  int8_t expected_feature[kFeatureSize] = {
      124, 105, 126, 103, 125, 101, 123, 100, 116, 98,  115, 97,  113, 90,
      91,  82,  104, 96,  117, 97,  121, 103, 126, 101, 125, 104, 126, 104,
      125, 101, 116, 90,  81,  74,  80,  71,  83,  76,  82,  71,
  };

  ASSERT_EQ(GenerateFeatures(g_yes_30ms_audio_data, g_yes_30ms_audio_data_size,
                             &g_features),
            kAnetRuntimeOk);
  for (size_t i = 0; i < kFeatureSize; i++) {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
    // FFT optimization for the Xtensa HiFi architecture may result in slightly
    // different output.
    EXPECT_NEAR(g_features[0][i], expected_feature[i], 9);
#else
    EXPECT_EQ(g_features[0][i], expected_feature[i]);
#endif
  }
}

TEST(MicroSpeechTest, NoTest) {
  ASSERT_EQ(TestAudioSample("no", g_no_1000ms_audio_data,
                            g_no_1000ms_audio_data_size),
            kAnetRuntimeOk);
}

TEST(MicroSpeechTest, YesTest) {
  ASSERT_EQ(TestAudioSample("yes", g_yes_1000ms_audio_data,
                            g_yes_1000ms_audio_data_size),
            kAnetRuntimeOk);
}

TEST(MicroSpeechTest, SilenceTest) {
  ASSERT_EQ(TestAudioSample("silence", g_silence_1000ms_audio_data,
                            g_silence_1000ms_audio_data_size),
            kAnetRuntimeOk);
}

TEST(MicroSpeechTest, NoiseTest) {
  ASSERT_EQ(TestAudioSample("silence", g_noise_1000ms_audio_data,
                            g_noise_1000ms_audio_data_size),
            kAnetRuntimeOk);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
