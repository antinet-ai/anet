#ifndef ANET_CHAT_DUAL_H
#define ANET_CHAT_DUAL_H
#include "anet_chat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

/* Starts the core-1 worker task. Called lazily by anet_chat_matvec_dual; call it
 * early to keep task creation out of timed regions. Idempotent. */
void anet_chat_dual_init(void);

/* The core-1 worker task (NULL before anet_chat_dual_init), e.g. for its stack high-water mark. */
TaskHandle_t anet_chat_dual_worker(void);

/* out[0..rows) = W·a, rows split between the calling core and a worker pinned
 * to core 1 (any type: F32, I8, T158, Q2). Bit-identical to anet_chat_matvec(w, a, out, 0, w->rows).
 * Not reentrant: call from a single task. */
void anet_chat_matvec_dual(const anet_chat_tensor *w, const anet_chat_act *a, float *out);

/* anet_chat_act_build_lut with the groups split between the two cores. Same result (table and
 * a->lut_type). Short vectors (< 16 groups) are built on the calling core only. Not reentrant. */
void anet_chat_act_build_lut_dual(anet_chat_act *a);

/* anet_chat_act_build_lut_q2 with the groups split between the two cores. Same result (table and
 * a->lut_type). Short vectors (< 16 groups) are built on the calling core only. Not reentrant. */
void anet_chat_act_build_lut_q2_dual(anet_chat_act *a);

/* anet_chat_lut_hook for the forward pass: anet_chat_act_build_lut_q2_dual (type ANET_CHAT_Q2) or
 * anet_chat_act_build_lut_dual (ANET_CHAT_T158). Bit-identical to the 1-core builders. Not reentrant. */
void anet_chat_lut_dual(anet_chat_act *a, int type);

/* Attention of one layer with the query heads split between the calling core (heads
 * [0, ceil(n_heads/2))) and the core-1 worker (the rest): anet_chat_attn_heads on each half, so the
 * result is bit-identical to the single-core forward. Use as anet_chat_attn_hook. Not reentrant. */
void anet_chat_attn_dual(const anet_chat_model *m, anet_chat_state *s, int l, int pos);

#endif
