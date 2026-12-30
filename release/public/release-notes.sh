#!/usr/bin/env bash
# Prints the notes of a public release page (specs/0181 OPR-6, OPR-8, OPR-12):
#
#   release/public/release-notes.sh <release number> <source commit> "<release key line>" <repository page>
set -euo pipefail

[ $# -eq 4 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
number="$1" commit="$2" release_key="$3" repository_page="$4"

cat <<NOTES
Preview release $number of anet, built and signed by the release workflow from source commit \`$commit\`.

Release key: \`$release_key\`

It is a preview for Linux x86-64 with glibc 2.34 or later (RHEL 9, Debian 12, Ubuntu 22.04 and later) and for Macs with Apple chips and macOS 15 or later. Install it on either:

\`\`\`bash
curl -fsSLO $repository_page/releases/download/release-$number/install.sh && bash install.sh --release $number
\`\`\`

The licences of everything in the release are in its \`LICENSES.txt\`.

Coming from release 1 or 2 on Linux: \`anet update\` does not take this release, so remove the installed service first and then install. The site in \`/var/lib/anet\`, with its models and records, stays where it is. Limits you set at the first install are not kept. If you set any, note them from the \`ExecStart\` line of \`/etc/systemd/system/anet.service\` first, remove the service, check and unpack the archive by hand as shown below, and run \`sudo ./anet service install --memory-mib <MiB> --threads <n>\` in its folder instead of \`install.sh\`.

\`\`\`bash
sudo anet service uninstall
curl -fsSLO $repository_page/releases/download/release-$number/install.sh && bash install.sh --release $number --enterprise
\`\`\`

Check an archive by hand; for a Mac write \`macos-aarch64\` in place of \`linux-x86_64\`, and \`shasum -a 256 -c\` in place of \`sha256sum -c\`:

\`\`\`bash
sha256sum -c anet-$number-linux-x86_64.tar.gz.sha256
cosign verify-blob anet-$number-linux-x86_64.tar.gz --bundle anet-$number-linux-x86_64.tar.gz.sigstore.json \\
  --certificate-identity $repository_page/.github/workflows/release.yml@refs/tags/release-$number \\
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
\`\`\`

SDKs at this release: \`pip install antinet==0.$number.0\`, \`npm install antinet@0.$number.0\`, \`dotnet add package Antinet --version 0.$number.0\`, \`cargo add anet-client@0.$number.0\`.

Signed models (\`anet-models-$number-*.tar.gz\`), signed with the models key in \`antinet-models-key.json\`: the OpenVINO runtime and the sensor-pattern scorer, for Linux x86-64 only. A site trusts them only when it names the key, and imports them into a running service as an Engineer:

\`\`\`bash
anet serve --vendor-keys antinet-models-key.json=inference-runtime,sensor-pattern
tar -xzf anet-models-$number-sensor-pattern.tar.gz && anet import anet-models-$number-sensor-pattern --as <engineer>
\`\`\`

\`anet-sign-$number-linux-x86_64.tar.gz\` and \`anet-sign-$number-macos-aarch64.tar.gz\` hold \`anet-sign\`, for signing your own models.
NOTES
