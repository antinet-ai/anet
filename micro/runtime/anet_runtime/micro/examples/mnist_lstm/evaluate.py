"""LSTM model evaluation for MNIST recognition

Run:
bazel build anet_runtime/micro/examples/mnist_lstm:evaluate
bazel-bin/anet_runtime/micro/examples/mnist_lstm/evaluate
--model_path=".tflite file path" --img_path="MNIST image path"

"""

import argparse
import logging
import os

import numpy as np
from PIL import Image

from anet_runtime_micro.python.anet_runtime_micro import runtime


def read_img(img_path):
  """Read MNIST image

  Args:
      img_path (str): path to a MNIST image

  Returns:
      np.array : image in the correct np.array format
  """
  image = Image.open(img_path)
  data = np.asarray(image, dtype=np.float32)
  if data.shape not in [(28, 28), (28, 28, 1)]:
    raise ValueError(
      "Invalid input image shape (MNIST image should have shape 28*28 or 28*28*1)"
    )
  # Normalize the image if necessary
  if data.max() > 1:
    data = data / 255.0
  # Model inference requires batch size one
  data = data.reshape((1, 28, 28))
  return data


def quantize_input_data(data, input_details):
  """quantize the input data using scale and zero point

  Args:
      data (np.array in float): input data for the interpreter
      input_details : output of get_input_details from the anet_micro_runtime interpreter.
  """
  # Get input quantization parameters
  data_type = input_details["dtype"]
  input_quantization_parameters = input_details["quantization_parameters"]
  input_scale, input_zero_point = (
    input_quantization_parameters["scales"][0],
    input_quantization_parameters["zero_points"][0],
  )
  # quantize the input data
  data = data / input_scale + input_zero_point
  return data.astype(data_type)


def dequantize_output_data(data, output_details):
  """Dequantize the data

  Args:
      data (int8 or int16): integer data that need to be dequantized
      output_details : output of get_output_details from the anet_micro_runtime interpreter.
  """
  output_quantization_parameters = output_details["quantization_parameters"]
  output_scale, output_zero_point = (
    output_quantization_parameters["scales"][0],
    output_quantization_parameters["zero_points"][0],
  )
  # Caveat: anet_micro_runtime_output_quant need to be converted to float to avoid integer overflow during dequantization
  # e.g., (anet_micro_runtime_output_quant -output_zero_point) and (anet_micro_runtime_output_quant + (-output_zero_point))
  # can produce different results (int8 calculation)
  return output_scale * (data.astype("float") - output_zero_point)


def anet_micro_runtime_predict(anet_micro_runtime_interpreter, data):
  """Predict using the anet_micro_runtime interpreter

  Args:
      anet_micro_runtime_interpreter (Interpreter): ANET_MICRO_RUNTIME interpreter
      data (np.array): data that need to be predicted

  Returns:
      prediction (np.array): predicted results from the model using ANET_MICRO_RUNTIME interpreter
  """
  anet_micro_runtime_interpreter.set_input(data, 0)
  anet_micro_runtime_interpreter.invoke()
  return anet_micro_runtime_interpreter.get_output(0)


def predict(interpreter, data):
  """Use ANET_MICRO_RUNTIME interpreter to predict a MNIST image

  Args:
      interpreter (runtime.Interpreter): the ANET_MICRO_RUNTIME python interpreter
      data (np.array): data to be predicted

  Returns:
      np.array : predicted probability (integer version if quantized) for each class (digit 0-9)
  """

  input_details = interpreter.get_input_details(0)
  # Quantize the input if the model is quantized
  if input_details["dtype"] != np.float32:
    data = quantize_input_data(data, input_details)
  interpreter.set_input(data, 0)
  interpreter.invoke()
  anet_micro_runtime_output = interpreter.get_output(0)

  # LSTM is stateful, reset the state after the usage since each image is independent
  interpreter.reset()
  output_details = interpreter.get_output_details(0)
  if output_details["dtype"] == np.float32:
    return anet_micro_runtime_output[0].astype("float")
  # Dequantize the output for quantized model
  return dequantize_output_data(anet_micro_runtime_output[0], output_details)


def predict_image(interpreter, image_path):
  """Use ANET_MICRO_RUNTIME interpreter to predict a MNIST image

  Args:
      interpreter (runtime.Interpreter): the ANET_MICRO_RUNTIME python interpreter
      image_path (str): path for the image that need to be tested

  Returns:
      np.array : predicted probability (integer version if quantized) for each class (digit 0-9)
  """
  data = read_img(image_path)
  return predict(interpreter, data)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--model_path",
    default="/tmp/lstm_trained_model/lstm.tflite",
    help="the trained model path.",
  )
  parser.add_argument(
    "--img_path",
    default="/tmp/samples/sample0.jpg",
    help="path for the image to be predicted.",
  )
  args, _ = parser.parse_known_args()

  if not os.path.exists(args.model_path):
    raise ValueError(
      "Model file does not exist. Please check the .tflite model path."
    )
  if not os.path.exists(args.img_path):
    raise ValueError("Image file does not exist. Please check the image path.")

  anet_micro_runtime_interpreter = runtime.Interpreter.from_file(args.model_path)
  category_probabilities = predict_image(anet_micro_runtime_interpreter, args.img_path)
  predicted_category = np.argmax(category_probabilities)
  logging.info(
    "Model predicts the image as %i with probability %.2f",
    predicted_category,
    category_probabilities[predicted_category],
  )


if __name__ == "__main__":
  main()
