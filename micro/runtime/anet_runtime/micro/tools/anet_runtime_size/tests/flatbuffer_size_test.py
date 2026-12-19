import os

import unittest
from anet_runtime_micro.anet_framework.lite.micro.tools.anet_runtime_size.src import (
  flatbuffer_size,
)


class FlatbufferSizeTest(unittest.TestCase):
  def _compareFile(self, file1, data2):
    with open(file1, 'rb') as f1:
      data1 = f1.read()
    self.assertEqual(data1, data2.encode())

  def testCompareWithAnetRuntime(self):
    root_dir = os.path.split(os.path.abspath(__file__))[0]

    in_filename = root_dir + '/simple_add_model.tflite'
    gold_json_file = root_dir + '/gold_simple_add_model_json.txt'
    gold_html_file = root_dir + '/gold_simple_add_model_html.txt'

    with open(in_filename, 'rb') as f:
      model = f.read()

    html_string, formatted_json = flatbuffer_size.convert_anet_runtime_to_html(model)

    self._compareFile(gold_json_file, formatted_json)
    self._compareFile(gold_html_file, html_string)


if __name__ == '__main__':
  unittest.main()
