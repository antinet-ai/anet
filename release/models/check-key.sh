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
# anet-sign writes RFC 8410 version 2 keys (the seed and the public key);
# OpenSSL 3.0, on the build machine, reads only version 1. The seed is taken
# from the fixed version 2 layout and wrapped as version 1, and the public
# key is derived from it, never read from the file.
VERSION_2_PREFIX = bytes.fromhex("3051020101300506032b657004220420")
VERSION_1_PREFIX = bytes.fromhex("302e020100300506032b657004220420")
SEED_BYTES = 32
with open(signing_path, encoding="utf-8") as handle:
    private_der = base64.b64decode(json.load(handle)["ed25519_pkcs8"], validate=True)
with open(public_path, encoding="utf-8") as handle:
    committed = json.load(handle)["ed25519"]
if private_der.startswith(VERSION_2_PREFIX):
    seed = private_der[len(VERSION_2_PREFIX) : len(VERSION_2_PREFIX) + SEED_BYTES]
elif private_der.startswith(VERSION_1_PREFIX) and len(private_der) == len(VERSION_1_PREFIX) + SEED_BYTES:
    seed = private_der[len(VERSION_1_PREFIX) :]
else:
    sys.exit(f"check-key.sh: {signing_path} does not hold an Ed25519 PKCS#8 key")
if len(seed) != SEED_BYTES:
    sys.exit(f"check-key.sh: {signing_path} holds a truncated Ed25519 key")
derived = subprocess.run(
    ["openssl", "pkey", "-inform", "DER", "-pubout", "-outform", "DER"],
    input=VERSION_1_PREFIX + seed,
    capture_output=True,
    check=True,
).stdout
# An Ed25519 SubjectPublicKeyInfo ends with the 32-byte raw public key.
if base64.b64encode(derived[-32:]).decode() != committed:
    sys.exit(f"check-key.sh: {signing_path} is not the private half of {public_path}")
print(f"check-key.sh: {signing_path} matches {public_path}")
PYTHON
