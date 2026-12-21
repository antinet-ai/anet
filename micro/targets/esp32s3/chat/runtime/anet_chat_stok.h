#ifndef ANET_CHAT_STOK_H
#define ANET_CHAT_STOK_H
/* Scored-piece tokenizer (specs/0122): BPE over scored pieces with byte fallback, for completion models
 * run in completion mode. Plain C99 like anet_chat_tok: no allocation, no RAM tables; the blob may
 * live in memory-mapped flash. Encode uses about 3 KB of stack.
 *
 * Encoding: spaces (0x20) at the start and end of the text are dropped and every run of spaces
 * inside it becomes one; a non-empty text then gets one space in front. Each UTF-8 character is
 * the piece with its bytes, or, when no piece has them, one byte token per byte (a byte that
 * does not start a valid sequence is a character of its own). Then the adjacent pair whose
 * joined bytes are a piece with the highest score is merged, ties to the leftmost pair, until no
 * pair merges. Byte tokens never merge.
 *
 * Blob format "stok" v1 (little-endian; its converter was retired by specs/0152, its packs are still read):
 *   header (60 bytes), u32 fields after the 4-byte magic "STOK":
 *     [ 4] version = 1           [ 8] total_len (== blob length)
 *     [12] vocab (<= 65535)      [16] begin id     [20] end id     [24] unknown id
 *     [28] byte_first: the 256 byte tokens are byte_first .. byte_first + 255, byte b at byte_first + b
 *     [32] max_piece_bytes (1 .. ANET_CHAT_STOK_MAX_PIECE, the longest piece)
 *     [36] off_scores        [40] off_piece_off     [44] off_sorted     [48] n_sorted
 *     [52] off_piece_bytes   [56] n_piece_bytes
 *   offsets are from the blob start:
 *   scores      f32[vocab], finite (4-byte aligned).
 *   piece_off   u32[vocab + 1] (4-byte aligned): piece i's bytes are piece_bytes[piece_off[i],
 *               piece_off[i+1]); piece_off[0] = 0, non-decreasing, piece_off[vocab] = n_piece_bytes.
 *               The begin, end and unknown ids and the byte tokens have no bytes; every other
 *               piece has 1 .. max_piece_bytes.
 *   sorted      u16[n_sorted] (2-byte aligned): the ids of every piece with bytes, in strictly
 *               increasing order of their bytes (memcmp order, a prefix first), for lookup.
 *   piece_bytes u8[n_piece_bytes].
 */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ANET_CHAT_STOK_MAGIC "STOK"
#define ANET_CHAT_STOK_VERSION 1
#define ANET_CHAT_STOK_HDR_BYTES 60
#define ANET_CHAT_STOK_MAX_PIECE 64
/* Longest text encode takes, in bytes (a completion-mode message and its framing). */
#define ANET_CHAT_STOK_MAX_TEXT 1040

typedef struct {
    int vocab, begin, end, unknown, byte_first, max_piece_bytes, n_sorted;
    const float *scores;         /* [vocab] */
    const uint32_t *piece_off;   /* [vocab + 1] */
    const uint16_t *sorted;      /* [n_sorted] */
    const uint8_t *piece_bytes;
} anet_chat_stok;

/* Validates the blob (header, section bounds and alignment, piece offsets and lengths, scores,
 * the sorted index) and points t into it. blob must be 4-byte aligned and stay alive and
 * unmodified while t is used. 0, or ANET_CHAT_ERR_BOUNDS (too short, misaligned, total_len != len,
 * a section outside the blob) or ANET_CHAT_ERR_SHAPE (bad magic or version, or any other
 * invariant). */
int anet_chat_stok_init(anet_chat_stok *t, const uint8_t *blob, size_t len);

/* Plain text (len bytes) -> ids in out[0..n). Returns n, or -1 when len is over
 * ANET_CHAT_STOK_MAX_TEXT or the ids do not fit cap (out is then partially written). */
int anet_chat_stok_encode(const anet_chat_stok *t, const char *text, size_t len, uint16_t *out, int cap);

/* Token id's bytes -> out[0..n): a piece's bytes, a byte token's one byte, nothing for the begin,
 * end and unknown ids. Returns n, -1 if cap < n, or ANET_CHAT_ERR_TOKEN for an id outside
 * [0, vocab). */
int anet_chat_stok_decode(const anet_chat_stok *t, int id, uint8_t *out, int cap);

/* 1 for the begin, end and unknown ids, which end a completion and are never streamed. */
int anet_chat_stok_is_special(const anet_chat_stok *t, int id);

#ifdef __cplusplus
}
#endif
#endif
