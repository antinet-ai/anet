#ifndef ANET_CHAT_DIAGNOSTICS_H
#define ANET_CHAT_DIAGNOSTICS_H

#include "anet_chat.h"
#include "anet_chat_boot.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Diagnostics build only (ANET_CHAT_DIAGNOSTICS, specs/0115 SMV-1): measures how fast both cores
 * read the staged model's matrices from PSRAM and from flash, times decoder steps split into
 * matrix work, LM head, lookup-table builds and the rest, checks the matrix kernels against the
 * naive kernel on random matrices (SMV-3), and prints one "anet-diag <name> <value>" line per
 * figure followed by the console's exit marker. Runs once, right after the
 * model is staged and before the link serves it; decoder steps write KV positions 0 to 2, which
 * the conversation overwrites. */
void anet_chat_diagnostics_run(const anet_chat_model *model, anet_chat_state *state,
                               const anet_chat_boot_info *staging);

#ifdef __cplusplus
}
#endif

#endif
