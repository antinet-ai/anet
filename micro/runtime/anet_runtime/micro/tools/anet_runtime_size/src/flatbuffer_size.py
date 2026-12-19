import json
import sys

from anet_runtime_micro.anet_framework.lite.micro.tools.anet_runtime_size.src import (
  flatbuffer_size_wrapper_pybind,
)
from anet_runtime_micro.anet_framework.lite.micro.tools.anet_runtime_size.src import (
  flatbuffer_size_graph,
)
from anet_runtime_micro.anet_framework.lite.micro.tools.anet_runtime_size.src import (
  flatbuffer_size_graph_html_converter,
)


def convert_anet_runtime_to_html(in_flatbuf):
  """Given a input anet_runtime flatbuffer, returns a html and a json with size info"""
  size_wrapper = flatbuffer_size_wrapper_pybind.FlatbufferSize()
  out_json = size_wrapper.convertToJsonString(in_flatbuf)
  json_as_dict = json.loads(out_json)

  formatted_json = json.dumps(json_as_dict)

  graph_builder = flatbuffer_size_graph.FlatbufferSizeGraph()
  graph_builder.create_graph(json_as_dict)

  html_converter = flatbuffer_size_graph_html_converter.HtmlConverter()
  html_string = graph_builder.display_graph(html_converter)

  return html_string, formatted_json


def main(argv):
  try:
    anet_runtime_input = argv[1]
    html_output = argv[2]
  except IndexError:
    print("Usage: %s <input anet_runtime> <output html>" % (argv[0]))
  else:
    with open(anet_runtime_input, 'rb') as f:
      in_flatbuf = f.read()

    html_string = convert_anet_runtime_to_html(in_flatbuf)[0]

    with open(html_output, 'w') as f:
      f.write(html_string)


if __name__ == '__main__':
  main(sys.argv)
