"""Antinet runtime Python Interface: Sanity check."""

import os
import re
import tempfile
import unittest

from anet_runtime_micro.anet_framework.lite.micro.tools import test_utils
from anet_runtime_micro.anet_framework.lite.micro.tools import visualize


class VisualizeTest(unittest.TestCase):
  def testTensorTypeToName(self):
    self.assertEqual('FLOAT32', visualize.TensorTypeToName(0))

  def testBuiltinCodeToName(self):
    self.assertEqual('HASHTABLE_LOOKUP', visualize.BuiltinCodeToName(10))

  def testFlatbufferToDict(self):
    model = test_utils.build_mock_flatbuffer_model()
    model_dict = visualize.CreateDictFromFlatbuffer(model)
    self.assertEqual(test_utils.ANET_RUNTIME_SCHEMA_VERSION, model_dict['version'])
    self.assertEqual(1, len(model_dict['subgraphs']))
    self.assertEqual(2, len(model_dict['operator_codes']))
    self.assertEqual(3, len(model_dict['buffers']))
    self.assertEqual(3, len(model_dict['subgraphs'][0]['tensors']))
    self.assertEqual(0, model_dict['subgraphs'][0]['tensors'][0]['buffer'])

  def testVisualize(self):
    model = test_utils.build_mock_flatbuffer_model()
    tmp_dir = tempfile.mkdtemp()
    model_filename = os.path.join(tmp_dir, 'model.tflite')
    with open(model_filename, 'wb') as model_file:
      model_file.write(model)

    html_text = visualize.create_html(model_filename)

    # It's hard to test debug output without doing a full HTML parse,
    # but at least sanity check that expected identifiers are present.
    self.assertRegex(
      html_text, re.compile(r'%s' % model_filename, re.MULTILINE | re.DOTALL)
    )
    self.assertRegex(
      html_text, re.compile(r'input_tensor', re.MULTILINE | re.DOTALL)
    )
    self.assertRegex(
      html_text, re.compile(r'constant_tensor', re.MULTILINE | re.DOTALL)
    )
    self.assertRegex(html_text, re.compile(r'ADD', re.MULTILINE | re.DOTALL))


if __name__ == '__main__':
  unittest.main()
