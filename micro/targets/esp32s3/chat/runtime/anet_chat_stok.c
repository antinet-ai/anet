/* Scored-piece tokenizer (runtime/anet_chat_stok.h). Plain C99: no allocation, no IO. */
#include "anet_chat_stok.h"

#include <math.h>
#include <string.h>

#include "anet_chat.h"

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* A section of size bytes at off lies after the header and inside the blob, aligned to align. */
static int section(uint32_t off, uint64_t size, size_t len, uint32_t align) {
    if (off < ANET_CHAT_STOK_HDR_BYTES || off > len || size > len - off) return ANET_CHAT_ERR_BOUNDS;
    if (off % align) return ANET_CHAT_ERR_SHAPE;
    return 0;
}

static int piece_len(const anet_chat_stok *t, int id) {
    return (int)(t->piece_off[id + 1] - t->piece_off[id]);
}

static int is_byte_token(const anet_chat_stok *t, int id) {
    return id >= t->byte_first && id < t->byte_first + 256;
}

/* memcmp order with a prefix first: <0, 0 or >0 for a against b. */
static int compare_bytes(const uint8_t *a, int a_len, const uint8_t *b, int b_len) {
    int shorter = a_len < b_len ? a_len : b_len;
    int c = memcmp(a, b, (size_t)shorter);
    if (c != 0) return c;
    return a_len - b_len;
}

int anet_chat_stok_init(anet_chat_stok *t, const uint8_t *b, size_t len) {
    memset(t, 0, sizeof *t);
    if (!b || len < ANET_CHAT_STOK_HDR_BYTES || ((uintptr_t)b & 3)) return ANET_CHAT_ERR_BOUNDS;
    if (memcmp(b, ANET_CHAT_STOK_MAGIC, 4) != 0 || rd32(b + 4) != ANET_CHAT_STOK_VERSION)
        return ANET_CHAT_ERR_SHAPE;
    if (rd32(b + 8) != len) return ANET_CHAT_ERR_BOUNDS;
    uint32_t vocab = rd32(b + 12), begin = rd32(b + 16), end = rd32(b + 20), unknown = rd32(b + 24);
    uint32_t byte_first = rd32(b + 28), max_piece = rd32(b + 32), n_sorted = rd32(b + 48);
    uint32_t n_piece_bytes = rd32(b + 56);
    if (vocab < 1 || vocab > 0xFFFF || begin >= vocab || end >= vocab || unknown >= vocab ||
        (uint64_t)byte_first + 256 > vocab || max_piece < 1 || max_piece > ANET_CHAT_STOK_MAX_PIECE ||
        n_sorted > vocab)
        return ANET_CHAT_ERR_SHAPE;
    int r;
    if ((r = section(rd32(b + 36), 4 * (uint64_t)vocab, len, 4)) ||
        (r = section(rd32(b + 40), 4 * ((uint64_t)vocab + 1), len, 4)) ||
        (r = section(rd32(b + 44), 2 * (uint64_t)n_sorted, len, 2)) ||
        (r = section(rd32(b + 52), n_piece_bytes, len, 1)))
        return r;
    t->vocab = (int)vocab;
    t->begin = (int)begin;
    t->end = (int)end;
    t->unknown = (int)unknown;
    t->byte_first = (int)byte_first;
    t->max_piece_bytes = (int)max_piece;
    t->n_sorted = (int)n_sorted;
    t->scores = (const float *)(const void *)(b + rd32(b + 36));
    t->piece_off = (const uint32_t *)(const void *)(b + rd32(b + 40));
    t->sorted = (const uint16_t *)(const void *)(b + rd32(b + 44));
    t->piece_bytes = b + rd32(b + 52);

    if (t->piece_off[0] != 0 || t->piece_off[vocab] != n_piece_bytes) return ANET_CHAT_ERR_SHAPE;
    uint32_t with_bytes = 0;
    for (int id = 0; id < t->vocab; id++) {
        if (t->piece_off[id + 1] < t->piece_off[id] || !isfinite(t->scores[id])) return ANET_CHAT_ERR_SHAPE;
        int n = piece_len(t, id);
        int has_no_bytes = id == t->begin || id == t->end || id == t->unknown || is_byte_token(t, id);
        if (has_no_bytes ? n != 0 : (n < 1 || n > t->max_piece_bytes)) return ANET_CHAT_ERR_SHAPE;
        if (n > 0) with_bytes++;
    }
    if (with_bytes != n_sorted) return ANET_CHAT_ERR_SHAPE;
    for (int i = 0; i < t->n_sorted; i++) {
        int id = t->sorted[i];
        if (id >= t->vocab || piece_len(t, id) == 0) return ANET_CHAT_ERR_SHAPE;
        if (i > 0) {
            int previous = t->sorted[i - 1];
            if (compare_bytes(t->piece_bytes + t->piece_off[previous], piece_len(t, previous),
                              t->piece_bytes + t->piece_off[id], piece_len(t, id)) >= 0)
                return ANET_CHAT_ERR_SHAPE;
        }
    }
    return 0;
}

/* The id of the piece whose bytes are s[0..n), or -1. */
static int lookup(const anet_chat_stok *t, const uint8_t *s, int n) {
    if (n < 1 || n > t->max_piece_bytes) return -1;
    int lo = 0, hi = t->n_sorted - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2, id = t->sorted[mid];
        int c = compare_bytes(t->piece_bytes + t->piece_off[id], piece_len(t, id), s, n);
        if (c == 0) return id;
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int utf8_length(uint8_t lead) {
    if (lead >= 0xC2 && lead <= 0xDF) return 2;
    if (lead >= 0xE0 && lead <= 0xEF) return 3;
    if (lead >= 0xF0 && lead <= 0xF4) return 4;
    return 1;
}

/* Bytes of the character at s[0..n): its full UTF-8 sequence when every continuation byte is
 * there, else 1. */
static int character_length(const uint8_t *s, int n) {
    int need = utf8_length(s[0]);
    if (need > n) return 1;
    for (int i = 1; i < need; i++)
        if ((s[i] & 0xC0) != 0x80) return 1;
    return need;
}

/* The spaces rule of the header: none at either end, one for every run, one in front. */
static int normalize(const char *text, size_t len, uint8_t *normal) {
    int n = 0;
    int pending_space = 1;
    for (size_t i = 0; i < len; i++) {
        uint8_t byte = (uint8_t)text[i];
        if (byte == ' ') {
            pending_space = 1;
            continue;
        }
        if (pending_space) normal[n++] = ' ';
        pending_space = 0;
        normal[n++] = byte;
    }
    return n;
}

int anet_chat_stok_encode(const anet_chat_stok *t, const char *text, size_t len, uint16_t *out, int cap) {
    if (len > ANET_CHAT_STOK_MAX_TEXT) return -1;
    uint8_t normal[ANET_CHAT_STOK_MAX_TEXT + 1];
    /* symbol k covers normal[start[k], start[k + 1]); start[n_symbols] is the text's end */
    uint16_t start[ANET_CHAT_STOK_MAX_TEXT + 2];
    const int n_normal = normalize(text, len, normal);
    int n_symbols = 0;
    for (int at = 0; at < n_normal;) {
        int n = character_length(normal + at, n_normal - at), id = lookup(t, normal + at, n);
        if (id >= 0) {
            if (n_symbols >= cap) return -1;
            start[n_symbols] = (uint16_t)at;
            out[n_symbols++] = (uint16_t)id;
        } else {
            for (int k = 0; k < n; k++) {
                if (n_symbols >= cap) return -1;
                start[n_symbols] = (uint16_t)(at + k);
                out[n_symbols++] = (uint16_t)(t->byte_first + normal[at + k]);
            }
        }
        at += n;
    }
    start[n_symbols] = (uint16_t)n_normal;
    for (;;) {
        int best = -1, best_id = -1;
        float best_score = -INFINITY;
        for (int k = 0; k + 1 < n_symbols; k++) {
            if (is_byte_token(t, out[k]) || is_byte_token(t, out[k + 1])) continue;
            int id = lookup(t, normal + start[k], start[k + 2] - start[k]);
            if (id >= 0 && t->scores[id] > best_score) {
                best = k;
                best_id = id;
                best_score = t->scores[id];
            }
        }
        if (best < 0) break;
        out[best] = (uint16_t)best_id;
        memmove(out + best + 1, out + best + 2, sizeof(uint16_t) * (size_t)(n_symbols - best - 2));
        memmove(start + best + 1, start + best + 2, sizeof(uint16_t) * (size_t)(n_symbols - best - 1));
        n_symbols--;
    }
    return n_symbols;
}

int anet_chat_stok_decode(const anet_chat_stok *t, int id, uint8_t *out, int cap) {
    if (id < 0 || id >= t->vocab) return ANET_CHAT_ERR_TOKEN;
    if (is_byte_token(t, id)) {
        if (cap < 1) return -1;
        out[0] = (uint8_t)(id - t->byte_first);
        return 1;
    }
    int n = piece_len(t, id);
    if (n > cap) return -1;
    memcpy(out, t->piece_bytes + t->piece_off[id], (size_t)n);
    return n;
}

int anet_chat_stok_is_special(const anet_chat_stok *t, int id) {
    return id == t->begin || id == t->end || id == t->unknown;
}
