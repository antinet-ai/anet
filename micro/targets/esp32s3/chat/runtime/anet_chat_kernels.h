#ifndef ANET_CHAT_KERNELS_H
#define ANET_CHAT_KERNELS_H
#include <stddef.h>
#include <stdint.h>

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#include "sdkconfig.h"
#define ANET_CHAT_HOT IRAM_ATTR
#else
#define ANET_CHAT_HOT
#endif

/* 1 where Q2 rows run on the ESP32-S3's SIMD unit (anet_chat_q2_simd.S), 0 elsewhere. */
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
#define ANET_CHAT_Q2_SIMD 1
#else
#define ANET_CHAT_Q2_SIMD 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ANET_CHAT_F32 = 0, ANET_CHAT_I8 = 1, ANET_CHAT_T158 = 2, ANET_CHAT_Q2 = 3 } anet_chat_wtype;

typedef struct {
    int32_t type, rows, cols, cols_pad;
    uint32_t row_bytes;
    const uint8_t *data; /* 64-byte aligned (pack invariant); T158: row_bytes = cols_pad/5, cols_pad % 20 == 0;
                            Q2: row_bytes = cols_pad/4, cols_pad % 16 == 0 (both: rows multiple of 4 bytes) */
    const float *scale; /* NULL for F32 */
    int32_t simd;       /* Q2 rows run on the SIMD kernel (anet_chat_q2_simd_eligible), set by the loader */
} anet_chat_tensor;

typedef struct {
    int n, n_pad;
    float scale;
    int8_t *q;   /* caller-allocated, n_pad = pad20(n) entries (zero past n) */
    int16_t *lut; /* caller-allocated, keep 4-byte aligned: anet_chat_lut_bytes(n_pad) bytes for T158,
                     anet_chat_lut_q2_bytes(n) for Q2 (one LUT per activation vector, for one type) */
    const float *f;
    int32_t lut_type; /* anet_chat_wtype the table in lut was built for (ANET_CHAT_T158 / ANET_CHAT_Q2) or
                         ANET_CHAT_LUT_NONE: set by the full LUT builders, cleared by anet_chat_act_quant */
    int8_t *planes;   /* caller-allocated, 16-byte aligned, anet_chat_planes_bytes(n) bytes, for SIMD Q2 rows */
    int32_t q_sum;    /* sum of q[0..n), set with planes */
    int32_t planes_ready; /* set by anet_chat_act_build_planes, cleared by anet_chat_act_quant */
} anet_chat_act;

#define ANET_CHAT_LUT_NONE 0

/* 1 if anet_chat_matvec may run w on a: I8/F32 always; T158 needs a T158 table of a vector with
 * n_pad == w->cols_pad, Q2 a Q2 table with n == w->cols. anet_chat_matvec asserts it once per call
 * (not per row) unless ANET_CHAT_LUT_CHECK is 0 (default: 0 under NDEBUG, else 1). */
static inline int anet_chat_lut_ok(const anet_chat_tensor *w, const anet_chat_act *a) {
    if (w->simd) return a->planes_ready && a->n == w->cols;
    if (w->type == ANET_CHAT_T158) return a->lut_type == ANET_CHAT_T158 && a->n_pad == w->cols_pad;
    if (w->type == ANET_CHAT_Q2) return a->lut_type == ANET_CHAT_Q2 && a->n == w->cols;
    return 1;
}

/* Matvec output (I8, T158, Q2): out[r] = (float)acc * w->scale[r] * a->scale, acc = exact int32
 * sum over the row of (integer weight) * a->q. Integer weights: I8 the byte, T158 trit t in
 * {-1,0,1}, Q2 2c-3 in {-3,-1,1,3} for the 2-bit code c (so Q2's per-row scale is half the
 * quantizer's absmean s: (2c-3) * s/2 = (c-1.5) * s).
 *
 * LUT kernels (T158, Q2): a row is read as aligned little-endian 32-bit words; each weight byte b
 * of group g (one byte per group: 5 activations for T158, 4 for Q2) adds one int16 table entry
 * T_g[b], so acc = sum_g T_g[row byte g]. The tables of the four groups of one word are
 * interleaved: entry b of group g lives at
 *     lut[256 * (g & ~3) + 4 * b + (g & 3)]
 * (a 1024-entry / 2 KiB block per 4 groups; on Xtensa one addx8 per byte plus a constant
 * 0/2/4/6 load offset reaches it). The same kernel loop serves both types; only the tables differ:
 *  - T158 (anet_chat_act_build_lut, groups = n_pad/5): T_g[b] = sum_i (d_i - 1) * q[5g+i], b = sum_i d_i 3^i
 *    for b < 243; entries 243..255 are 0.
 *  - Q2 (anet_chat_act_build_lut_q2, groups = pad16(n)/4): T_g[b] = sum_{i<4} (2 c_i - 3) * x_i with
 *    c_i = (b >> 2i) & 3 and x_i = q[4g+i] if 4g+i < n else 0 (activations past n are zero, so Q2
 *    padding contributes exactly 0 whatever its codes). Built per group from two 16-entry
 *    partial tables (x0,x1 and x2,x3) by repeated +2x steps: T_g[lo + 16 hi] = A[lo] + B[hi].
 *    |T| <= 4 * 3 * 127 = 1524. The stored entry carries a lane bias: lut[...] = T_g[b] + K for
 *    g & 1 == 0 and T_g[b] - K for g & 1 == 1 (K = 4096). Every weight word looks up each of its
 *    four lanes exactly once, so the biases cancel in each word and acc is exact; the bias lets
 *    the builder write two entries with one 32-bit add (no borrow between the int16 fields).
 *    anet_chat_matvec needs the Q2 LUT of a vector with a->n == w->cols. */
/* SIMD Q2 kernel (ANET_CHAT_Q2_SIMD builds): acc = 2 * sum(c * q) - 3 * q_sum over the row, the
 * same integer as the table kernel. It reads 64 columns per 16 row bytes, so it takes Q2 rows of a
 * whole number of 16 bytes; the activations are read as planes: for each 64-column block b,
 *     planes[64 b + 16 k + j] = q[64 b + 4 j + k]   (0 for columns >= n)
 * so plane k of block b meets the codes at bits 2k..2k+1 of the block's 16 row bytes. */
int anet_chat_q2_simd_eligible(int32_t type, uint32_t row_bytes);
size_t anet_chat_planes_bytes(int n);
void anet_chat_act_build_planes(anet_chat_act *a); /* sets planes, q_sum and planes_ready */
int anet_chat_pad20(int n);
int anet_chat_pad16(int n);
size_t anet_chat_lut_bytes(int n_pad);  /* T158 LUT for n_pad = pad20(n) activations */
size_t anet_chat_lut_q2_bytes(int n);   /* Q2 LUT for n activations: pad16(n)/4 groups * 512 bytes */
uint32_t anet_chat_t158_row_bytes(int cols_pad);
uint32_t anet_chat_q2_row_bytes(int cols_pad);
void anet_chat_act_quant(anet_chat_act *a, const float *x, int n); /* also clears a->lut_type */
void anet_chat_act_build_lut(anet_chat_act *a);    /* sets a->lut_type = ANET_CHAT_T158 */
void anet_chat_act_build_lut_q2(anet_chat_act *a); /* sets a->lut_type = ANET_CHAT_Q2 */
/* Q2 groups [g_lo, g_hi) only (a split of anet_chat_act_build_lut_q2, e.g. across cores; disjoint
 * ranges write disjoint entries; split on multiples of 4 to keep each core on whole blocks).
 * Does not tag a: the caller sets a->lut_type = ANET_CHAT_Q2 once all groups are built. */
void anet_chat_act_build_lut_q2_groups(const anet_chat_act *a, int g_lo, int g_hi);
void anet_chat_matvec(const anet_chat_tensor *w, const anet_chat_act *a, float *out, int row_lo, int row_hi);
void anet_chat_matvec_naive(const anet_chat_tensor *w, const anet_chat_act *a, float *out, int row_lo, int row_hi);

#ifdef __cplusplus
}
#endif

#endif
