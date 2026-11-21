#!/bin/bash

set -euo pipefail

echo "##[section]Preparing source distribution..."
python ops/prepare_sdist.py

echo "##[section]Building a source distribution..."
python -m build --sdist python/ --outdir .

echo "##[section]Testing the source distribution..."
python -m pip install --force-reinstall -v anet_trees-*.tar.gz
python -m pytest -v -rxXs --fulltrace --durations=0 tests/python/test_sklearn_integration.py

# Deploy source distribution to S3
for file in ./anet_trees-*.tar.gz
do
  mv "${file}" "${file%.tar.gz}+${COMMIT_ID}.tar.gz"
done
python -m awscli s3 cp anet_trees-*.tar.gz s3://anet_trees-wheels/ --acl public-read --region us-west-2 || true
