#!/usr/bin/env bash
set -e
# Download buildifier.
wget https://github.com/bazelbuild/buildtools/releases/download/v10.0.1/buildifier-linux-amd64
mv buildifier-linux-amd64 buildifier
chmod +x buildifier
sudo mv buildifier /usr/local/bin/.

# Download buildozer.
wget https://github.com/bazelbuild/buildtools/releases/download/v10.0.1/buildozer-linux-amd64
mv buildozer-linux-amd64 buildozer
chmod +x buildozer
sudo mv buildozer /usr/local/bin/.
