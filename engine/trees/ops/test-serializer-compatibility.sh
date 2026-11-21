#!/bin/bash

set -euo pipefail

echo "##[section]Building AnetTrees..."
mkdir -p build
cd build
cmake .. -GNinja
ninja
cd ..

CURRENT_VERSION=$(cat python/anet_trees/VERSION)

echo "##[section]Testing serialization: 3.9 -> ${CURRENT_VERSION}"
pip install --force-reinstall anet_trees==3.9.0 anet_trees_runtime==3.9.0
python tests/serializer/compatibility_tester.py --task save --checkpoint-path checkpoint.bin \
  --model-pickle-path model.pkl --expected-anet_trees-version 3.9.0
PYTHONPATH=./python/ python tests/serializer/compatibility_tester.py --task load \
  --checkpoint-path checkpoint.bin --model-pickle-path model.pkl \
  --expected-anet_trees-version ${CURRENT_VERSION}

echo "##[section]Testing serialization: 4.3.0 -> ${CURRENT_VERSION}"
pip install --force-reinstall anet_trees==4.3.0
python tests/serializer/compatibility_tester.py --task save --checkpoint-path checkpoint.bin \
  --model-pickle-path model.pkl --expected-anet_trees-version 4.3.0
PYTHONPATH=./python/ python tests/serializer/compatibility_tester.py --task load \
  --checkpoint-path checkpoint.bin --model-pickle-path model.pkl \
  --expected-anet_trees-version ${CURRENT_VERSION}

echo "##[section]Testing serialization: ${CURRENT_VERSION} -> ${CURRENT_VERSION}"
PYTHONPATH=./python/ python tests/serializer/compatibility_tester.py --task save \
  --checkpoint-path checkpoint.bin --model-pickle-path model.pkl \
  --expected-anet_trees-version ${CURRENT_VERSION}
PYTHONPATH=./python/ python tests/serializer/compatibility_tester.py --task load \
  --checkpoint-path checkpoint.bin --model-pickle-path model.pkl \
  --expected-anet_trees-version ${CURRENT_VERSION}
