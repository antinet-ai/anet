"""Writes a chat pack v4 (runtime/anet_chat_pack.h) with F32 weights and a scored-piece tokenizer.

Layout: the 76-byte header, padding to 64, the tensor table (52 bytes an entry), padding to 64,
then the payload: every tensor at a 64-byte offset in table order, the tokenizer last. The
header's fnv1a covers the payload and its crc32 the whole image with the crc32 field zero.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from codon_checkpoint import NORM_EPS, ROPE_THETA, Checkpoint, runtime_row_order

PACK_MAGIC = 0x4D4C4C45
PACK_VERSION = 4
HEADER_FORMAT = "<II8i2f2i5I"
ENTRY_FORMAT = "<24s4i3I"
TYPE_F32, TYPE_BLOB = 0, 4
KV_FLOAT, KV_INT8 = 0, 1
ALIGNMENT = 64
LAYER_SLOTS = ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate", "w_up", "w_down")


def _pad(size: int) -> int:
    return (-size) % ALIGNMENT


def fnv1a32(data: bytes) -> int:
    value = 0x811C9DC5
    for byte in data:
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return value


def runtime_tensors(checkpoint: Checkpoint) -> list[tuple[str, np.ndarray]]:
    """The checkpoint's tensors under the runtime's names and in its layout: norms as one row,
    query and key rows reordered to the runtime's rotary pairing."""
    shape = checkpoint.shape
    query_order = runtime_row_order(shape.n_heads, shape.head_dim)
    key_order = runtime_row_order(shape.n_kv_heads, shape.head_dim)
    tensors = [("embed", checkpoint.embed), ("norm_final", checkpoint.norm_final.reshape(1, -1))]
    for layer in range(shape.n_layers):
        by_slot = {
            "attn_norm": checkpoint.attn_norm[layer].reshape(1, -1),
            "wq": checkpoint.wq[layer][query_order],
            "wk": checkpoint.wk[layer][key_order],
            "wv": checkpoint.wv[layer],
            "wo": checkpoint.wo[layer],
            "ffn_norm": checkpoint.ffn_norm[layer].reshape(1, -1),
            "w_gate": checkpoint.w_gate[layer],
            "w_up": checkpoint.w_up[layer],
            "w_down": checkpoint.w_down[layer],
        }
        tensors.extend((f"L{layer}.{slot}", by_slot[slot]) for slot in LAYER_SLOTS)
    return tensors


def write_pack(checkpoint: Checkpoint, tokenizer_blob: bytes, kv_type: int) -> bytes:
    if kv_type not in (KV_FLOAT, KV_INT8):
        raise ValueError(f"kv_type {kv_type} is neither {KV_FLOAT} (float) nor {KV_INT8} (int8)")
    shape = checkpoint.shape
    tensors = runtime_tensors(checkpoint)
    n_tensors = len(tensors) + 1
    header_size = struct.calcsize(HEADER_FORMAT)
    table_off = header_size + _pad(header_size)
    table_size = n_tensors * struct.calcsize(ENTRY_FORMAT)
    payload_off = table_off + table_size + _pad(table_off + table_size)

    entries, payload = [], bytearray()
    for name, tensor in tensors:
        rows, cols = tensor.shape
        payload += b"\0" * _pad(payload_off + len(payload))
        data_off = payload_off + len(payload)
        payload += np.ascontiguousarray(tensor, dtype="<f4").tobytes()
        entries.append(struct.pack(ENTRY_FORMAT, name.encode(), TYPE_F32, rows, cols, cols, 4 * cols, data_off, 0))
    payload += b"\0" * _pad(payload_off + len(payload))
    blob_off = payload_off + len(payload)
    payload += tokenizer_blob
    blob_size = len(tokenizer_blob)
    entries.append(struct.pack(ENTRY_FORMAT, b"tokenizer", TYPE_BLOB, 1, blob_size, blob_size, blob_size, blob_off, 0))

    fields = [PACK_MAGIC, PACK_VERSION, shape.dim, shape.hidden, shape.n_layers, shape.n_heads,
              shape.n_kv_heads, shape.head_dim, shape.vocab, shape.seq_len, ROPE_THETA, NORM_EPS,
              kv_type, n_tensors, table_off, payload_off, len(payload)]
    fnv = fnv1a32(bytes(payload))
    head = struct.pack(HEADER_FORMAT, *fields, 0, fnv)
    body = b"\0" * (table_off - header_size) + b"".join(entries)
    body += b"\0" * (payload_off - table_off - len(b"".join(entries)))
    image = head + body + bytes(payload)
    crc = zlib.crc32(image)
    return struct.pack(HEADER_FORMAT, *fields, crc, fnv) + image[header_size:]
