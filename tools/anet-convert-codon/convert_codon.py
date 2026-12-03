"""Converts the imported story checkpoint and vocabulary into Antinet Codon Story's chat pack
(specs/0122, E32-6).

    uv run --locked python convert_codon.py --weights <file> --vocabulary <file> --out <pack>
        [--kv-cache int8|float]

Each input must match its SHA-256 in inputs.json; the pack carries F32 weights, the KV cache type
asked for (int8 for the board) and the scored-piece tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from codon_checkpoint import CheckpointError, read_checkpoint
from codon_pack import KV_FLOAT, KV_INT8, write_pack
from codon_vocabulary import VocabularyError, build_blob, read_vocabulary

INPUTS_PATH = Path(__file__).resolve().parent / "inputs.json"
KV_TYPES = {"int8": KV_INT8, "float": KV_FLOAT}


class InputError(ValueError):
    pass


def check_digest(path: Path, expected: str, what: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise InputError(f"{path} is not the pinned {what}: SHA-256 {actual}, expected {expected}")


def convert(weights: Path, vocabulary: Path, kv_cache: str) -> bytes:
    pinned = json.loads(INPUTS_PATH.read_text())
    check_digest(weights, pinned["weights_sha256"], "checkpoint")
    check_digest(vocabulary, pinned["vocabulary_sha256"], "vocabulary")
    checkpoint = read_checkpoint(weights)
    tokens = read_vocabulary(vocabulary)
    if len(tokens.pieces) != checkpoint.shape.vocab:
        raise InputError(f"the vocabulary holds {len(tokens.pieces)} pieces, the checkpoint {checkpoint.shape.vocab}")
    return write_pack(checkpoint, build_blob(tokens), KV_TYPES[kv_cache])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kv-cache", choices=sorted(KV_TYPES), default="int8")
    arguments = parser.parse_args(argv)
    try:
        pack = convert(arguments.weights, arguments.vocabulary, arguments.kv_cache)
    except (InputError, CheckpointError, VocabularyError) as error:
        print(f"anet-convert-codon: {error}", file=sys.stderr)
        return 2
    arguments.out.write_bytes(pack)
    print(f"anet-convert-codon: wrote {arguments.out} ({len(pack)} bytes, SHA-256 {hashlib.sha256(pack).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
