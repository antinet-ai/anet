#!/usr/bin/env bash
# Stops unless a signing key is the private half of a committed public key
# (specs/0086 PSM-10):
#
#   release/models/check-key.sh <signing-key.json> <public-key.json>
#
# It derives the Ed25519 public key from the signing key with OpenSSL and
# compares it with the public file's. The ML-DSA-65 half is made in the same
# `anet-sign keygen` run and stored with it, so a key swapped for another
# changes both; the build machine's OpenSSL 3.0 has no ML-DSA to derive with.
set -euo pipefail

[ $# -eq 2 ] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
signing_key="$1" public_key="$2"

python3 -I - "$signing_key" "$public_key" <<'PYTHON'
import base64
import json
import subprocess
import sys

signing_path, public_path = sys.argv[1], sys.argv[2]
with open(signing_path, encoding="utf-8") as handle:
    private_der = base64.b64decode(json.load(handle)["ed25519_pkcs8"], validate=True)
with open(public_path, encoding="utf-8") as handle:
    committed = json.load(handle)["ed25519"]
derived = subprocess.run(
    ["openssl", "pkey", "-inform", "DER", "-pubout", "-outform", "DER"],
    input=private_der,
    capture_output=True,
    check=True,
).stdout
# An Ed25519 SubjectPublicKeyInfo ends with the 32-byte raw public key.
if base64.b64encode(derived[-32:]).decode() != committed:
    sys.exit(f"check-key.sh: {signing_path} is not the private half of {public_path}")
print(f"check-key.sh: {signing_path} matches {public_path}")
PYTHON
