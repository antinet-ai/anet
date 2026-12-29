#include "anet-backend-impl.h"
#include "anet-feats.h"

#if defined(__aarch64__) || defined(_M_ARM64)

static int anet_backend_cpu_aarch64_score() {
    int score = 1;
    const anet_feats_arch64_runtime_t af = anet_feats_get_arch64_runtime();
    ANET_UNUSED(af);

#ifdef ANET_USE_DOTPROD
    if (!af.has_dotprod) { return 0; }
    score += 1<<1;
#endif
#ifdef ANET_USE_FP16_VECTOR_ARITHMETIC
    if (!af.has_fp16) { return 0; }
    score += 1<<2;
#endif
#ifdef ANET_USE_SVE
    if (!af.has_sve) { return 0; }
    score += 1<<3;
#endif
#ifdef ANET_USE_MATMUL_INT8
    if (!af.has_i8mm) { return 0; }
    score += 1<<4;
#endif
#ifdef ANET_USE_SVE2
    if (!af.has_sve2) { return 0; }
    score += 1<<5;
#endif
#ifdef ANET_USE_SME
    if (!af.has_sme) { return 0; }
    score += 1<<6;
#endif

    return score;
}

ANET_BACKEND_DL_SCORE_IMPL(anet_backend_cpu_aarch64_score)

# endif // defined(__aarch64__) || defined(_M_ARM64)
