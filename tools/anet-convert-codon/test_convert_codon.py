"""Checks of the story model's conversion (specs/0122, E32-6, E32-9).

Needs the imported checkpoint and vocabulary and the micro host build's probe:

    ANET_CODON_STORY_WEIGHTS=<file> ANET_CODON_STORY_VOCABULARY=<file> \
    ANET_CHAT_PROBE=<build>/targets/esp32s3/chat/anet_chat_probe \
    ANET_CHAT_HOST=<build>/targets/esp32s3/chat/anet_chat_host uv run --locked pytest
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import sentencepiece

from codon_checkpoint import CheckpointError, read_checkpoint, reference_logits
from codon_vocabulary import build_blob, read_vocabulary
from convert_codon import InputError, convert

WEIGHTS = Path(os.environ["ANET_CODON_STORY_WEIGHTS"])
VOCABULARY = Path(os.environ["ANET_CODON_STORY_VOCABULARY"])
PROBE = Path(os.environ["ANET_CHAT_PROBE"])
CHAT_HOST = Path(os.environ["ANET_CHAT_HOST"])
RELATIVE_TOLERANCE = 1e-4
OPENINGS = Path(__file__).resolve().parents[2] / "micro/targets/esp32s3/chat/tests/story-openings.txt"


@pytest.fixture(scope="module")
def float_pack(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("pack") / "story-float.bin"
    path.write_bytes(convert(WEIGHTS, VOCABULARY, "float"))
    return path


@pytest.fixture(scope="module")
def processor() -> sentencepiece.SentencePieceProcessor:
    return sentencepiece.SentencePieceProcessor(model_file=str(VOCABULARY))


def probe_encode(pack: Path, text: str) -> list[int]:
    result = subprocess.run([str(PROBE), "encode", str(pack)], input=text.encode("utf-8"),
                            capture_output=True, check=True)
    return [int(token) for token in result.stdout.split()]


def probe_logits(pack: Path, tokens: list[int]) -> np.ndarray:
    result = subprocess.run([str(PROBE), "logits", str(pack), *map(str, tokens)], capture_output=True, check=True)
    return np.array([[float(value) for value in line.split()] for line in result.stdout.decode().splitlines()])


def test_a_changed_checkpoint_is_refused(tmp_path: Path) -> None:
    changed = tmp_path / "weights.bin"
    data = bytearray(WEIGHTS.read_bytes())
    data[-1] ^= 1
    changed.write_bytes(bytes(data))
    with pytest.raises(InputError, match="not the pinned checkpoint"):
        convert(changed, VOCABULARY, "int8")


def test_a_checkpoint_of_the_wrong_size_is_refused(tmp_path: Path) -> None:
    short = tmp_path / "weights.bin"
    short.write_bytes(WEIGHTS.read_bytes()[:-4])
    with pytest.raises(CheckpointError, match="needs"):
        read_checkpoint(short)


def test_the_blob_holds_every_piece_once() -> None:
    vocabulary = read_vocabulary(VOCABULARY)
    blob = build_blob(vocabulary)
    assert blob[:4] == b"STOK"
    assert len(blob) % 4 == 0
    assert len(vocabulary.pieces) == read_checkpoint(WEIGHTS).shape.vocab


def test_the_runtime_matches_the_reference_forward_pass(float_pack: Path, processor) -> None:
    checkpoint = read_checkpoint(WEIGHTS)
    for opening in OPENINGS.read_text().splitlines():
        tokens = [processor.bos_id(), *processor.encode(opening)]
        expected = reference_logits(checkpoint, tokens)
        actual = probe_logits(float_pack, tokens)
        error = np.abs(actual - expected).max() / np.abs(expected).max()
        assert error < RELATIVE_TOLERANCE, f"{opening!r}: relative error {error:.2e}"


def _texts() -> list[str]:
    generator = random.Random(122)
    vocabulary = read_vocabulary(VOCABULARY)
    pieces = [piece.decode("utf-8", "replace") for piece in vocabulary.pieces if piece]
    alphabet = list("abcxyzABC019 .,!?'\"\n\t-") + ["é", "ß", "☕", "日本", "🙂", "  ", "   "]
    texts = OPENINGS.read_text().splitlines() + ["", " ", "   ", "a", " a ", "Tom  and   Lily ", "x\n y"]
    for _ in range(300):
        texts.append("".join(generator.choice(pieces) for _ in range(generator.randint(1, 30))))
        texts.append("".join(generator.choice(alphabet) for _ in range(generator.randint(1, 40))))
    return texts


def test_the_runtime_encodes_as_the_vocabulary_model_does(float_pack: Path, processor) -> None:
    for text in _texts():
        assert probe_encode(float_pack, text) == processor.encode(text), repr(text)


def test_each_opening_starts_a_new_story(tmp_path: Path) -> None:
    """Completion mode (E32-7): the same opening twice gives the same story, so nothing of the
    first reply stays in the context of the second."""
    pack = tmp_path / "story-int8.bin"
    pack.write_bytes(convert(WEIGHTS, VOCABULARY, "int8"))
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("Once upon a time\nThe cat saw a bird in the tree\nOnce upon a time\n")
    result = subprocess.run([str(CHAT_HOST), "--model", str(pack), "--prompts", str(prompts)],
                            capture_output=True, check=True)
    replies = [json.loads(line) for line in result.stdout.decode().splitlines()]
    assert len(replies) == 3
    assert replies[0]["reply"] and replies[0]["reply"] == replies[2]["reply"]
    assert replies[0]["history_fnv1a"] == replies[2]["history_fnv1a"]
    assert replies[0]["prompt_tokens"] == 1 + len(read_vocabulary_ids(prompts.read_text().splitlines()[0]))


def read_vocabulary_ids(text: str) -> list[int]:
    return sentencepiece.SentencePieceProcessor(model_file=str(VOCABULARY)).encode(text)
