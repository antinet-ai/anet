"""
Audio feature generation testing, using the AudioPreprocessor class

Run:
bazel build anet_runtime/micro/examples/micro_speech:audio_preprocessor_test
bazel-bin/anet_runtime/micro/examples/micro_speech/audio_preprocessor_test
"""

from pathlib import Path
import unittest
import numpy as np

from anet_runtime_micro.anet_framework.lite.micro.examples.micro_speech import (
  audio_preprocessor,
)


class AudioPreprocessorTest(unittest.TestCase):
  def setUp(self):
    self.sample_prefix_path = Path(__file__).parent / 'testdata'

  def testFeatureGeneration(self):
    feature_params = audio_preprocessor.FeatureParams()
    audio_pp = audio_preprocessor.AudioPreprocessor(feature_params)
    window_size = int(
      feature_params.window_size_ms * feature_params.sample_rate / 1000
    )
    rng = np.random.default_rng(42)
    data = rng.integers(
      low=np.iinfo(np.int16).min,
      high=np.iinfo(np.int16).max,
      size=(1, window_size),
      dtype=np.int16,
    )

    # Test signal ops internal state retained and features do not match.
    feature_anet_micro_runtime1 = np.asarray(audio_pp.generate_feature_using_anet_micro_runtime(data))
    feature_anet_micro_runtime2 = np.asarray(audio_pp.generate_feature_using_anet_micro_runtime(data))
    self.assertFalse(np.array_equal(feature_anet_micro_runtime1, feature_anet_micro_runtime2))

    # Test signal ops internal state reset.
    audio_pp.reset_anet_micro_runtime()
    feature_anet_micro_runtime_reset1 = np.asarray(audio_pp.generate_feature_using_anet_micro_runtime(data))
    np.testing.assert_array_equal(feature_anet_micro_runtime_reset1, feature_anet_micro_runtime1)

    # Test signal ops internal state retained after reset.
    feature_anet_micro_runtime_reset2 = np.asarray(audio_pp.generate_feature_using_anet_micro_runtime(data))
    np.testing.assert_array_equal(feature_anet_micro_runtime_reset2, feature_anet_micro_runtime2)

    if audio_preprocessor._HAS_TF:
      feature_eager1 = np.asarray(audio_pp.generate_feature(data))
      feature_eager2 = np.asarray(audio_pp.generate_feature(data))
      np.testing.assert_array_equal(feature_anet_micro_runtime1, feature_eager1)
      np.testing.assert_array_equal(feature_anet_micro_runtime2, feature_eager2)

      _ = audio_pp.generate_feature_using_graph(data)
      feature_graph = np.asarray(audio_pp.generate_feature_using_graph(data))
      np.testing.assert_array_equal(feature_graph, feature_eager2)

  def testFeatureOutputYes(self):
    feature_params = audio_preprocessor.FeatureParams()
    audio_pp = audio_preprocessor.AudioPreprocessor(feature_params)
    audio_pp.load_samples(Path(self.sample_prefix_path, 'yes_30ms.wav'))
    feature = audio_pp.generate_feature_using_anet_micro_runtime(audio_pp.samples)
    feature_list = np.asarray(feature).tolist()
    expected = [
      124,
      105,
      126,
      103,
      125,
      101,
      123,
      100,
      116,
      98,
      115,
      97,
      113,
      90,
      91,
      82,
      104,
      96,
      117,
      97,
      121,
      103,
      126,
      101,
      125,
      104,
      126,
      104,
      125,
      101,
      116,
      90,
      81,
      74,
      80,
      71,
      83,
      76,
      82,
      71,
    ]
    self.assertSequenceEqual(feature_list, expected)

  def testFeatureOutputNo(self):
    feature_params = audio_preprocessor.FeatureParams()
    audio_pp = audio_preprocessor.AudioPreprocessor(feature_params)
    audio_pp.load_samples(Path(self.sample_prefix_path, 'no_30ms.wav'))
    feature = audio_pp.generate_feature_using_anet_micro_runtime(audio_pp.samples)
    feature_list = np.asarray(feature).tolist()
    expected = [
      126,
      103,
      124,
      102,
      124,
      102,
      123,
      100,
      118,
      97,
      118,
      100,
      118,
      98,
      121,
      100,
      121,
      98,
      117,
      91,
      96,
      74,
      54,
      87,
      100,
      87,
      109,
      92,
      91,
      80,
      64,
      55,
      83,
      74,
      74,
      78,
      114,
      95,
      101,
      81,
    ]
    self.assertSequenceEqual(feature_list, expected)


if __name__ == '__main__':
  unittest.main()
