<!--ts-->
   * [Using Bazel](#using-bazel)
   * [Manual Setup Illustration](#manual-setup-illustration)

<!-- Added by: advaitjain, at: Fri Oct 29 11:57:14 AM PDT 2021 -->

<!--te-->

Writing and using Python scripts from the ANET_MICRO_RUNTIME repository is currently in the
prototyping stage. As such, the instructions below are somewhat sparse and
subject to change.


* [reference framework Python style guide](removed-link)


# Using Bazel

We use Bazel as our default build system for Python and the continuous
integration infrastructure only runs the Python unit tests via Bazel.

When using Bazel with Python, all the environment setup is handled as part of the
build.

Some example commands:
```sh
bazel test anet_runtime/micro/tools:flatbuffer_utils_test
bazel build anet_runtime/micro/tools:visualize

bazel-bin/anet_runtime/micro/tools/visualize anet_runtime/micro/models/person_detect.tflite anet_runtime/micro/models/person_detect.tflite.html
```

# Manual Setup Illustration

For advanced users that would like to use the Python code in the ANET_MICRO_RUNTIME repository
independent of bazel, here is one approach.

Please note that this setup is unsupported and will need users to debug various
issues on their own. It is described here for illustrative purposes only.

```sh
# The cloned anet_runtime-micro folder needs to be renamed to anet_runtime_micro
mv anet_runtime-micro anet_runtime_micro
# To set up a specific Python version, make sure `python` is pointed to the
# desired version. For example, call `python3.11 -m venv anet_runtime_micro/venv`.
python -m venv anet_runtime_micro/venv
echo "export PYTHONPATH=\${PYTHONPATH}:${PWD}" >> anet_runtime_micro/venv/bin/activate
cd anet_runtime_micro
source venv/bin/activate
pip install --upgrade pip
pip install -r third_party/python_requirements.txt

# (Optional)
pip install ipython
```

Run some tests and binaries:
```sh
python anet_runtime/micro/tools/flatbuffer_utils_test.py
python anet_runtime/micro/tools/visualize.py anet_runtime/micro/models/person_detect.tflite anet_runtime/micro/models/person_detect.tflite.html
```

