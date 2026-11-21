#!/bin/bash

set -euo pipefail

conda --version
python --version

# Run coverage test
echo "##[section]Building AnetTrees..."
set -x
rm -rf build/
mkdir build
cd build
cmake .. -DTEST_COVERAGE=ON -DBUILD_CPP_TEST=ON -GNinja
ninja -v
cd ..

./build/anet_trees_cpp_test
PYTHONPATH=./python python -m pytest --cov=anet_trees -v -rxXs \
  --fulltrace --durations=0 tests/python
lcov --directory . --capture --output-file coverage.info
lcov --remove coverage.info '*anetcore*' --output-file coverage.info
lcov --remove coverage.info '*fmtlib*' --output-file coverage.info
lcov --remove coverage.info '*/usr/*' --output-file coverage.info
lcov --remove coverage.info '*googletest*' --output-file coverage.info
codecov
