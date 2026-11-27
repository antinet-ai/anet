/* The state buffers of a host build (specs/0113, ES3C-10 and ES3C-11): every buffer the model
 * needs comes from the C heap, sized as anet_chat_boot_stage sizes the device's. */
#include <stdlib.h>
#include <string.h>

#include "anet_chat.h"

typedef struct {
    size_t x, xb, xb2, q, att, hb, hb2, logits, xq, lut, planes, key_cache, value_cache, kf, vf, key_q,
        value_q, key_s, value_s;
} state_sizes;

static void sizes_for(const anet_chat_model *m, int seq_len, state_sizes *z) {
    const anet_chat_header *h = &m->h;
    const size_t seq = (size_t)seq_len, layers = (size_t)h->n_layers;
    const size_t q_dim = (size_t)h->n_heads * (size_t)h->head_dim;
    const size_t kv_dim = (size_t)h->n_kv_heads * (size_t)h->head_dim;
    const size_t dim = (size_t)h->dim;
    memset(z, 0, sizeof *z);
    z->x = dim * sizeof(float);
    z->xb = (q_dim > dim ? q_dim : dim) * sizeof(float);
    z->xb2 = dim * sizeof(float);
    z->q = q_dim * sizeof(float);
    z->att = (size_t)h->n_heads * seq * sizeof(float);
    z->hb = (size_t)h->hidden * sizeof(float);
    z->hb2 = z->hb;
    z->logits = (size_t)h->vocab * sizeof(float);
    z->xq = m->need_q ? (size_t)m->act_npad : 0;
    z->lut = m->need_lut ? m->lut_bytes : 0;
    z->planes = m->need_planes ? m->planes_bytes : 0;
    if (h->kv_type == 0) {
        z->key_cache = layers * seq * kv_dim * sizeof(float);
        z->value_cache = z->key_cache;
    } else {
        z->kf = kv_dim * sizeof(float);
        z->vf = z->kf;
        z->key_q = layers * seq * kv_dim;
        z->value_q = z->key_q;
        z->key_s = layers * seq * (size_t)h->n_kv_heads * sizeof(float);
        z->value_s = z->key_s;
    }
}

size_t anet_chat_state_bytes(const anet_chat_model *m, int seq_len) {
    if (seq_len < 1) return 0;
    state_sizes z;
    sizes_for(m, seq_len, &z);
    return z.x + z.xb + z.xb2 + z.q + z.att + z.hb + z.hb2 + z.logits + z.xq + z.lut + z.planes + z.key_cache +
           z.value_cache + z.kf + z.vf + z.key_q + z.value_q + z.key_s + z.value_s;
}

/* A buffer of `bytes`, or NULL for a buffer the model does not need; *failed is set when the heap
 * refuses one that is needed. */
static void *take(size_t bytes, int *failed) {
    if (bytes == 0) return NULL;
    void *buffer = calloc(1, bytes);
    if (buffer == NULL) *failed = 1;
    return buffer;
}

int anet_chat_state_alloc(anet_chat_state *s, const anet_chat_model *m, int seq_len) {
    memset(s, 0, sizeof *s);
    if (seq_len < 1) return ANET_CHAT_ERR_POS;
    state_sizes z;
    sizes_for(m, seq_len, &z);
    int failed = 0;
    s->seq_len = seq_len;
    s->x = take(z.x, &failed);
    s->xb = take(z.xb, &failed);
    s->xb2 = take(z.xb2, &failed);
    s->q = take(z.q, &failed);
    s->att = take(z.att, &failed);
    s->hb = take(z.hb, &failed);
    s->hb2 = take(z.hb2, &failed);
    s->logits = take(z.logits, &failed);
    s->xq = take(z.xq, &failed);
    s->lut = take(z.lut, &failed);
    s->planes = take(z.planes, &failed);
    s->key_cache = take(z.key_cache, &failed);
    s->value_cache = take(z.value_cache, &failed);
    s->kf = take(z.kf, &failed);
    s->vf = take(z.vf, &failed);
    s->key_q = take(z.key_q, &failed);
    s->value_q = take(z.value_q, &failed);
    s->key_s = take(z.key_s, &failed);
    s->value_s = take(z.value_s, &failed);
    if (failed) {
        anet_chat_state_free(s);
        return ANET_CHAT_ERR_NOMEM;
    }
    return 0;
}

void anet_chat_state_free(anet_chat_state *s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->q);
    free(s->att);
    free(s->hb);
    free(s->hb2);
    free(s->logits);
    free(s->xq);
    free(s->lut);
    free(s->planes);
    free(s->key_cache);
    free(s->value_cache);
    free(s->kf);
    free(s->vf);
    free(s->key_q);
    free(s->value_q);
    free(s->key_s);
    free(s->value_s);
    memset(s, 0, sizeof *s);
}
