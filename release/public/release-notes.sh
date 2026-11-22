#!/usr/bin/env bash
# Prints the notes of a public release page (specs/0079 PUB-5):
#
#   release/public/release-notes.sh <release number> <source commit> "<release key line>"
set -euo pipefail

[ $# -eq 3 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
number="$1" commit="$2" release_key="$3"

cat <<NOTES
Preview release $number of anet, built and signed by the release workflow from source commit \`$commit\`.

Release key: \`$release_key\`

Install on Linux (x86-64, arm64) or macOS (Apple silicon):

\`\`\`bash
curl -fsSLO https://github.com/antinet-ai/anet/releases/download/release-$number/install.sh && bash install.sh --release $number
\`\`\`

Check an archive by hand:

\`\`\`bash
sha256sum -c anet-$number-<platform>.tar.gz.sha256
cosign verify-blob anet-$number-<platform>.tar.gz --bundle anet-$number-<platform>.tar.gz.sigstore.json \\
  --certificate-identity https://github.com/antinet-ai/antinet/.github/workflows/release.yml@refs/tags/release-$number \\
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
\`\`\`

SDKs at this release: \`pip install antinet==0.$number.0\`, \`npm install antinet@0.$number.0\`, \`dotnet add package Antinet --version 0.$number.0\`, \`cargo add anet-client@0.$number.0\`.

Signed models (\`anet-models-$number-*.tar.gz\`), signed with the models key in \`antinet-models-key.json\`: the OpenVINO runtime for each platform, the sensor-pattern scorer and the object detector. A site trusts them only when it names the key, and imports them into a running service as an Engineer:

\`\`\`bash
anet serve --vendor-keys antinet-models-key.json=inference-runtime,sensor-pattern,object-detection
tar -xzf anet-models-$number-sensor-pattern.tar.gz && anet import anet-models-$number-sensor-pattern --as <engineer>
\`\`\`

\`anet-sign-$number-<platform>.tar.gz\` holds \`anet-sign\`, for signing your own models.

This is a preview: Windows and the vision tier are not in it yet.
NOTES
