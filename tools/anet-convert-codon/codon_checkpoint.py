"""Reads the imported story checkpoint and runs its float64 reference forward pass (specs/0122).

The checkpoint is seven little-endian int32 (dim, hidden, layers, heads, key-value heads, vocab,
context; a negative vocab would mean an untied output head, which is refused), then float32
tensors in this order: the embedding, every layer's attention norm, query, key, value and output
weights, every layer's feed-forward norm, gate, down and up weights, the final norm, and the
rotary cosines and sines. Linear weights are [out, in]. Its rotary pairs are interleaved
(elements 2j and 2j + 1 of a head); the runtime pairs element j with j + head_dim / 2, so the
converter reorders the query and key rows of every head.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_FORMAT = "<7i"
HEADER_BYTES = struct.calcsize(HEADER_FORMAT)
ROPE_THETA = 10000.0
NORM_EPS = 1e-5


class CheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class Shape:
    dim: int
    hidden: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab: int
    seq_len: int

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.head_dim * self.n_kv_heads


@dataclass(frozen=True)
class Checkpoint:
    shape: Shape
    embed: np.ndarray
    attn_norm: np.ndarray
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    ffn_norm: np.ndarray
    w_gate: np.ndarray
    w_down: np.ndarray
    w_up: np.ndarray
    norm_final: np.ndarray


def read_checkpoint(path: Path) -> Checkpoint:
    data = path.read_bytes()
    if len(data) < HEADER_BYTES:
        raise CheckpointError(f"{path} holds {len(data)} bytes, fewer than its {HEADER_BYTES}-byte header")
    dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len = struct.unpack_from(HEADER_FORMAT, data)
    if vocab < 0:
        raise CheckpointError(f"{path} has an untied output head (vocab {vocab}); the runtime ties it to the embedding")
    for name, value in (("dim", dim), ("hidden", hidden), ("layers", n_layers), ("heads", n_heads),
                        ("key-value heads", n_kv_heads), ("vocab", vocab), ("context", seq_len)):
        if value <= 0:
            raise CheckpointError(f"{path} has {name} {value}, not a positive count")
    if dim % n_heads or n_heads % n_kv_heads or (dim // n_heads) % 2:
        raise CheckpointError(
            f"{path}: dim {dim}, {n_heads} heads and {n_kv_heads} key-value heads give no even head size")
    shape = Shape(dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len)
    hd, kv = shape.head_dim, shape.kv_dim
    sizes = [
        ("embed", (vocab, dim)),
        ("attn_norm", (n_layers, dim)),
        ("wq", (n_layers, dim, dim)),
        ("wk", (n_layers, kv, dim)),
        ("wv", (n_layers, kv, dim)),
        ("wo", (n_layers, dim, dim)),
        ("ffn_norm", (n_layers, dim)),
        ("w_gate", (n_layers, hidden, dim)),
        ("w_down", (n_layers, dim, hidden)),
        ("w_up", (n_layers, hidden, dim)),
        ("norm_final", (dim,)),
        ("rope_cos", (seq_len, hd // 2)),
        ("rope_sin", (seq_len, hd // 2)),
    ]
    expected = HEADER_BYTES + 4 * sum(int(np.prod(size)) for _, size in sizes)
    if len(data) != expected:
        raise CheckpointError(f"{path} holds {len(data)} bytes; its header's shape needs {expected}")
    values = np.frombuffer(data, dtype="<f4", offset=HEADER_BYTES)
    tensors: dict[str, np.ndarray] = {}
    at = 0
    for name, size in sizes:
        count = int(np.prod(size))
        tensors[name] = values[at:at + count].reshape(size).astype(np.float32)
        at += count
    if not all(np.isfinite(tensor).all() for tensor in tensors.values()):
        raise CheckpointError(f"{path} holds a weight that is not finite")
    check_rotary_tables(shape, tensors["rope_cos"], tensors["rope_sin"])
    del tensors["rope_cos"], tensors["rope_sin"]
    return Checkpoint(shape=shape, **tensors)


def rotary_frequencies(head_dim: int) -> np.ndarray:
    return 1.0 / ROPE_THETA ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)


def check_rotary_tables(shape: Shape, cos: np.ndarray, sin: np.ndarray) -> None:
    """The stored tables must be the rotary angles of ROPE_THETA, which the pack header records."""
    angles = np.outer(np.arange(shape.seq_len, dtype=np.float64), rotary_frequencies(shape.head_dim))
    if not (np.allclose(cos, np.cos(angles), atol=1e-5) and np.allclose(sin, np.sin(angles), atol=1e-5)):
        raise CheckpointError(f"the checkpoint's rotary tables are not those of theta {ROPE_THETA}")


def runtime_row_order(n_heads: int, head_dim: int) -> np.ndarray:
    """Rows of the query or key weight in the runtime's rotary pairing: element 2j of each head
    goes to j and element 2j + 1 to j + head_dim / 2."""
    within_head = np.concatenate([np.arange(0, head_dim, 2), np.arange(1, head_dim, 2)])
    return np.concatenate([head * head_dim + within_head for head in range(n_heads)])


def _rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return weight * (x / np.sqrt(np.mean(x * x) + NORM_EPS))


def _rotate_interleaved(vector: np.ndarray, n_heads: int, head_dim: int, position: int) -> np.ndarray:
    angles = position * rotary_frequencies(head_dim)
    cos, sin = np.cos(angles), np.sin(angles)
    heads = vector.reshape(n_heads, head_dim // 2, 2)
    first, second = heads[..., 0], heads[..., 1]
    rotated = np.stack([first * cos - second * sin, first * sin + second * cos], axis=-1)
    return rotated.reshape(-1)


def reference_logits(checkpoint: Checkpoint, tokens: list[int]) -> np.ndarray:
    """The checkpoint's own forward pass in float64, in its own layout and rotary pairing: the
    logits after every token, one row per position."""
    shape = checkpoint.shape
    hd, group = shape.head_dim, shape.n_heads // shape.n_kv_heads
    weights = {name: getattr(checkpoint, name).astype(np.float64)
               for name in ("embed", "attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate",
                            "w_down", "w_up", "norm_final")}
    keys = np.zeros((shape.n_layers, len(tokens), shape.kv_dim))
    values = np.zeros((shape.n_layers, len(tokens), shape.kv_dim))
    rows = []
    for position, token in enumerate(tokens):
        if not 0 <= token < shape.vocab:
            raise CheckpointError(f"token {token} is outside the vocabulary of {shape.vocab}")
        x = weights["embed"][token].copy()
        for layer in range(shape.n_layers):
            normed = _rms_norm(x, weights["attn_norm"][layer])
            q = _rotate_interleaved(weights["wq"][layer] @ normed, shape.n_heads, hd, position)
            keys[layer, position] = _rotate_interleaved(weights["wk"][layer] @ normed, shape.n_kv_heads, hd, position)
            values[layer, position] = weights["wv"][layer] @ normed
            attended = np.zeros(shape.dim)
            for head in range(shape.n_heads):
                kv_head = head // group
                head_keys = keys[layer, :position + 1, kv_head * hd:(kv_head + 1) * hd]
                scores = head_keys @ q[head * hd:(head + 1) * hd] / np.sqrt(hd)
                weights_over_positions = np.exp(scores - scores.max())
                weights_over_positions /= weights_over_positions.sum()
                head_values = values[layer, :position + 1, kv_head * hd:(kv_head + 1) * hd]
                attended[head * hd:(head + 1) * hd] = weights_over_positions @ head_values
            x = x + weights["wo"][layer] @ attended
            normed = _rms_norm(x, weights["ffn_norm"][layer])
            gate = weights["w_gate"][layer] @ normed
            up = weights["w_up"][layer] @ normed
            x = x + weights["w_down"][layer] @ (gate / (1.0 + np.exp(-gate)) * up)
        rows.append(weights["embed"] @ _rms_norm(x, weights["norm_final"]))
    return np.stack(rows)
