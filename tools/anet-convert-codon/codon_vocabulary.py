"""Builds the runtime's scored-piece tokenizer blob ("STOK" v1, runtime/anet_chat_stok.h) from the
imported vocabulary model (specs/0122).

The runtime implements exactly one encoding: BPE over scored pieces with byte fallback, spaces
trimmed and collapsed, one space in front, no other normalization. A vocabulary set up any other
way is refused rather than encoded differently.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2

MAGIC = b"STOK"
VERSION = 1
HEADER_FORMAT = "<4s14I"
HEADER_BYTES = struct.calcsize(HEADER_FORMAT)
MAX_PIECE_BYTES = 64
SPACE_MARK = "▁"
BPE_MODEL_TYPE = 2
PIECE_NORMAL, PIECE_UNKNOWN, PIECE_CONTROL, PIECE_BYTE = 1, 2, 3, 6


class VocabularyError(ValueError):
    pass


@dataclass(frozen=True)
class Vocabulary:
    pieces: list[bytes]
    scores: list[float]
    begin: int
    end: int
    unknown: int
    byte_first: int


def read_vocabulary(path: Path) -> Vocabulary:
    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString(path.read_bytes())
    trainer, normalizer = model.trainer_spec, model.normalizer_spec
    expected = {
        "model type BPE": trainer.model_type == BPE_MODEL_TYPE,
        "byte fallback": trainer.byte_fallback,
        "whitespace as a prefix": not trainer.treat_whitespace_as_suffix,
        "identity normalization": normalizer.name == "identity" and not normalizer.precompiled_charsmap,
        "one space in front": normalizer.add_dummy_prefix,
        "extra spaces removed": normalizer.remove_extra_whitespaces,
        "spaces escaped": normalizer.escape_whitespaces,
    }
    missing = [name for name, holds in expected.items() if not holds]
    if missing:
        raise VocabularyError(f"{path} is not set up the way the runtime encodes: {', '.join(missing)}")
    pieces: list[bytes] = []
    scores: list[float] = []
    byte_ids: list[int] = []
    for index, piece in enumerate(model.pieces):
        scores.append(float(piece.score))
        if piece.type == PIECE_BYTE:
            byte_ids.append(index)
            if piece.piece != f"<0x{len(byte_ids) - 1:02X}>":
                raise VocabularyError(f"byte piece {index} is {piece.piece!r}, out of order")
            pieces.append(b"")
        elif piece.type in (PIECE_CONTROL, PIECE_UNKNOWN):
            pieces.append(b"")
        elif piece.type == PIECE_NORMAL:
            pieces.append(piece.piece.replace(SPACE_MARK, " ").encode("utf-8"))
        else:
            raise VocabularyError(f"piece {index} ({piece.piece!r}) has type {piece.type}, which the runtime does not take")
    if len(byte_ids) != 256 or byte_ids != list(range(byte_ids[0], byte_ids[0] + 256)):
        raise VocabularyError("the vocabulary does not hold 256 consecutive byte pieces")
    special = {"begin": trainer.bos_id, "end": trainer.eos_id, "unknown": trainer.unk_id}
    for name, index in special.items():
        if not 0 <= index < len(pieces) or pieces[index] != b"" or index in byte_ids:
            raise VocabularyError(f"the {name} id {index} is not a control piece of the vocabulary")
    unexpected_empty = [index for index, piece in enumerate(pieces)
                        if piece == b"" and index not in byte_ids and index not in special.values()]
    if unexpected_empty:
        raise VocabularyError(f"pieces {unexpected_empty} have no bytes and are neither special nor bytes")
    return Vocabulary(pieces, scores, special["begin"], special["end"], special["unknown"], byte_ids[0])


def build_blob(vocabulary: Vocabulary) -> bytes:
    pieces, vocab = vocabulary.pieces, len(vocabulary.pieces)
    longest = max(len(piece) for piece in pieces)
    if not 1 <= longest <= MAX_PIECE_BYTES or vocab > 0xFFFF:
        raise VocabularyError(f"{vocab} pieces up to {longest} bytes do not fit the blob")
    if len({piece for piece in pieces if piece}) != sum(1 for piece in pieces if piece):
        raise VocabularyError("two pieces have the same bytes")
    scores = np.asarray(vocabulary.scores, dtype="<f4").tobytes()
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    piece_off = np.asarray(offsets, dtype="<u4").tobytes()
    sorted_ids = sorted((index for index, piece in enumerate(pieces) if piece), key=lambda index: pieces[index])
    sorted_section = np.asarray(sorted_ids, dtype="<u2").tobytes()
    piece_bytes = b"".join(pieces)

    off_scores = HEADER_BYTES
    off_piece_off = off_scores + len(scores)
    off_sorted = off_piece_off + len(piece_off)
    off_piece_bytes = off_sorted + len(sorted_section)
    total = off_piece_bytes + len(piece_bytes)
    padding = (-total) % 4
    total += padding
    header = struct.pack(
        HEADER_FORMAT, MAGIC, VERSION, total, vocab, vocabulary.begin, vocabulary.end,
        vocabulary.unknown, vocabulary.byte_first, longest, off_scores, off_piece_off, off_sorted,
        len(sorted_ids), off_piece_bytes, len(piece_bytes))
    return header + scores + piece_off + sorted_section + piece_bytes + b"\0" * padding
