#ifndef ANET_CHAT_BOOT_H
#define ANET_CHAT_BOOT_H
/* Device boot shared by firmware/app and firmware/chat (ESP32-S3 only): mmap the pack, stage the
 * core into one PSRAM arena (anet_chat_stage.h policy, flash spill when it does not all fit), allocate
 * the state, and the DCache autoload over exactly that arena. No printing: each firmware reports
 * from anet_chat_boot_info and handles failures its own way (err holds one line, no "ANET_CHAT FAIL" prefix).
 *
 * PSRAM layout: ONE never-freed 64-aligned arena = [staged core units][K int8][V int8][K scales]
 * [V scales][logits]. Internal RAM: one block = LUT, int8 activations, floats, attention scores.
 *
 * Sizing (room(r) = min(PSRAM free - r, largest free PSRAM block)):
 *   - the KV cache gets the pack header's seq_len; only if even the "must" part of the core
 *     (norms, scales, attention weights) would not fit beside it in room(cfg.reserve) is seq_len
 *     shortened (clamped=1);
 *   - the core gets the rest of room(cfg.core_reserve) (minus cfg.force_spill bytes, a debug
 *     knob), staged in the anet_chat_stage priority order; the units that do not fit stay mapped from
 *     flash. core_reserve > reserve: a model that spills leaves more PSRAM free (the chat's
 *     margin) than one that only clamps its KV cache. */
#include <stddef.h>
#include <stdint.h>
#include "anet_chat.h"
#include "anet_chat_stage.h"

typedef struct {
    size_t reserve;      /* PSRAM kept free when sizing the KV cache (headroom the caller checks + slack) */
    size_t core_reserve; /* PSRAM kept free when sizing the staged core (>= reserve) */
    size_t force_spill; /* debug: at least this many core bytes stay in flash (0 = off) */
} anet_chat_boot_cfg;

typedef struct {
    /* anet_chat_boot_load */
    const void *img;
    size_t img_len;
    uint32_t part_addr;
    int64_t t_map_us, t_init_us;
    /* anet_chat_boot_stage */
    size_t ps_free, ps_big;  /* PSRAM free / largest block before staging */
    anet_chat_stage_plan plan;    /* core: psram_bytes staged, flash_bytes spilled */
    uint8_t *arena;          /* 64-aligned */
    size_t arena_bytes;      /* multiple of 64 */
    size_t kv_bytes;         /* each of S.key_q / S.value_q */
    size_t kvs_bytes;        /* each of S.key_s / S.value_s */
    size_t per_pos;          /* KV bytes per position (all layers, K + V + scales) */
    size_t logit_bytes;      /* vocab floats */
    size_t in_bytes;         /* the internal block */
    int seq_header, seq;     /* pack header seq_len; staged seq_len (S.seq_len) */
    int clamped;             /* seq < seq_header */
    int64_t t_copy_us;       /* core copy flash -> PSRAM */
} anet_chat_boot_info;

/* mmap the whole pack from the `model` partition and anet_chat_model_init (full-image CRC32). */
int anet_chat_boot_load(anet_chat_model *m, anet_chat_boot_info *bi, char *err, size_t err_n);

/* Stage the core and fill every buffer of s (seq_len, LUT, activations, floats, KV, logits);
 * anet_chat_attn_simd_ok must hold. 0 or -1 (err set). */
int anet_chat_boot_stage(anet_chat_model *m, anet_chat_state *s, const anet_chat_boot_cfg *cfg, anet_chat_boot_info *bi, char *err,
                    size_t err_n);

/* DCache autoload (miss trigger, size 3) over exactly the arena (on), or disabled (off). Returns the
 * ROM region-config result (0 ok). */
int anet_chat_boot_autoload(const anet_chat_boot_info *bi, int on);

#endif
