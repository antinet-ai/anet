"""Writes fuzz seeds from compiled card models (specs/0104, CFU-1).

Each seed is a model's header and protobuf with the sizes of every section after the protobuf set
to zero, so the parser takes the protobuf as the whole file and the fuzzer mutates the part it
parses rather than megabytes of weights it only hashes.

Usage: python3 -I make_seeds.py <output folder> <model.hef>...
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

MAGIC = 0x01484546
COMMON = struct.Struct(">III")
# Version 2: xxh3, ccws size, two reserved words. Version 3: xxh3, ccws size with padding, padding
# size, additional info size, protobuf xxh3, one reserved word.
DISTINCT = {2: struct.Struct(">QQQQ"), 3: struct.Struct(">QQIQQQ")}


def seed_of(model: bytes) -> bytes:
    magic, version, proto_size = COMMON.unpack_from(model)
    if magic != MAGIC:
        raise ValueError(f"not a compiled card model (magic {magic:#x})")
    if version not in DISTINCT:
        raise ValueError(f"header version {version} has no seed layout")
    distinct = DISTINCT[version]
    header_size = COMMON.size + distinct.size
    fields = list(distinct.unpack_from(model, COMMON.size))
    if version == 2:
        fields[1] = 0
    else:
        fields[1:5] = [0, 0, 0, 0]
    proto = model[header_size : header_size + proto_size]
    if len(proto) != proto_size:
        raise ValueError("the model is shorter than its protobuf")
    return COMMON.pack(magic, version, proto_size) + distinct.pack(*fields) + proto


def main() -> None:
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        path = Path(name)
        with path.open("rb") as handle:
            model = handle.read(64 * 1024 * 1024)
        seed = seed_of(model)
        (output / f"{path.stem}.seed").write_bytes(seed)
        print(f"{path.name}: {len(seed)} bytes")


if __name__ == "__main__":
    main()
