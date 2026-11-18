"""
Wake-word model testing, with audio preprocessing using MicroInterpreter

Run:
bazel build anet_runtime/micro/examples/micro_speech:evaluate_test
bazel-bin/anet_runtime/micro/examples/micro_speech/evaluate_test
"""

from pathlib import Path
import unittest
import numpy as np

from anet_runtime_micro.python.anet_runtime_micro import runtime
from anet_runtime_micro.anet_framework.lite.micro.examples.micro_speech import (
  audio_preprocessor,
)
from anet_runtime_micro.anet_framework.lite.micro.examples.micro_speech import evaluate


class MicroSpeechTest(unittest.TestCase):
  def setUp(self):
    base_dir = Path(__file__).parent
    model_prefix_path = base_dir / 'models'
    self.sample_prefix_path = base_dir / 'testdata'
    model_path = Path(model_prefix_path, 'micro_speech_quantized.tflite')
    self.anet_micro_runtime_interpreter = runtime.Interpreter.from_file(model_path)
    self.test_data = [
      ('no', 'no_1000ms.wav'),
      ('yes', 'yes_1000ms.wav'),
      ('silence', 'noise_1000ms.wav'),
      ('silence', 'silence_1000ms.wav'),
    ]

  def testModelAccuracyWithInt8Features(self):
    feature_params = audio_preprocessor.FeatureParams()
    audio_pp = audio_preprocessor.AudioPreprocessor(feature_params)
    for label, sample_name in self.test_data:
      # Load audio sample data
      sample_path = Path(self.sample_prefix_path, sample_name)
      audio_pp.load_samples(sample_path)

      # Generate feature data from audio samples.
      # Note that the noise estimate is reset each time generate_features()
      # is called.
      features = evaluate.generate_features(audio_pp)

      # Run model inference (quantized) on the feature data
      category_probabilities = evaluate.predict(self.anet_micro_runtime_interpreter, features)

      # Check the prediction result
      predicted_category = np.argmax(category_probabilities)
      category_names = evaluate.get_category_names()
      # Check the prediction
      self.assertEqual(category_names[predicted_category], label)

  def testModelAccuracyWithFloatFeatures(self):
    feature_params = audio_preprocessor.FeatureParams(use_float_output=True)
    audio_pp = audio_preprocessor.AudioPreprocessor(feature_params)
    for label, sample_name in self.test_data:
      # Load audio sample data
      sample_path = Path(self.sample_prefix_path, sample_name)
      audio_pp.load_samples(sample_path)

      # Generate feature data from audio samples.
      # Note that the noise estimate is reset each time generate_features()
      # is called.
      features = evaluate.generate_features(audio_pp)

      # Run model inference (quantized) on the feature data
      category_probabilities = evaluate.predict(self.anet_micro_runtime_interpreter, features)

      # Check the prediction result
      predicted_category = np.argmax(category_probabilities)
      category_names = evaluate.get_category_names()
      # Check the prediction
      self.assertEqual(category_names[predicted_category], label)


if __name__ == '__main__':
  unittest.main()
