#pragma once

#define ANET_COMMON_DECL_C
#include "anet-common.h"

#include "anet.h"

// ANET internal header

#ifdef __cplusplus
extern "C" {
#endif

// NOTE: these functions are defined as ANET_API because they used by the CPU backend

// Quantization
ANET_API void quantize_row_q1_0_ref(const float * ANET_RESTRICT x, block_q1_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q2_0_ref(const float * ANET_RESTRICT x, block_q2_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q4_0_ref(const float * ANET_RESTRICT x, block_q4_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q4_1_ref(const float * ANET_RESTRICT x, block_q4_1 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q5_0_ref(const float * ANET_RESTRICT x, block_q5_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q5_1_ref(const float * ANET_RESTRICT x, block_q5_1 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q8_0_ref(const float * ANET_RESTRICT x, block_q8_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q8_1_ref(const float * ANET_RESTRICT x, block_q8_1 * ANET_RESTRICT y, int64_t k);

ANET_API void quantize_row_mxfp4_ref(const float * ANET_RESTRICT x, block_mxfp4 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_nvfp4_ref(const float * ANET_RESTRICT x, block_nvfp4 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_f8_e4m3_ref(const float * ANET_RESTRICT x, anet_fp8_e4m3_t * ANET_RESTRICT y, int64_t k);

ANET_API void quantize_row_q2_K_ref(const float * ANET_RESTRICT x, block_q2_K * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q3_K_ref(const float * ANET_RESTRICT x, block_q3_K * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q4_K_ref(const float * ANET_RESTRICT x, block_q4_K * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q5_K_ref(const float * ANET_RESTRICT x, block_q5_K * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q6_K_ref(const float * ANET_RESTRICT x, block_q6_K * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_q8_K_ref(const float * ANET_RESTRICT x, block_q8_K * ANET_RESTRICT y, int64_t k);

ANET_API void quantize_row_tq1_0_ref(const float * ANET_RESTRICT x, block_tq1_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_tq2_0_ref(const float * ANET_RESTRICT x, block_tq2_0 * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_ptq1_0_ref(const float * ANET_RESTRICT x, block_ptq1_0 * ANET_RESTRICT y, int64_t k);

ANET_API void quantize_row_iq3_xxs_ref(const float * ANET_RESTRICT x, block_iq3_xxs * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_iq4_nl_ref (const float * ANET_RESTRICT x, block_iq4_nl  * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_iq4_xs_ref (const float * ANET_RESTRICT x, block_iq4_xs  * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_iq3_s_ref  (const float * ANET_RESTRICT x, block_iq3_s   * ANET_RESTRICT y, int64_t k);
ANET_API void quantize_row_iq2_s_ref  (const float * ANET_RESTRICT x, block_iq2_s   * ANET_RESTRICT y, int64_t k);

// Dequantization
ANET_API void dequantize_row_q1_0(const block_q1_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q2_0(const block_q2_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q4_0(const block_q4_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q4_1(const block_q4_1 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q5_0(const block_q5_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q5_1(const block_q5_1 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q8_0(const block_q8_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
//ANET_API void dequantize_row_q8_1(const block_q8_1 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);

ANET_API void dequantize_row_mxfp4(const block_mxfp4 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_nvfp4(const block_nvfp4 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_f8_e4m3(const anet_fp8_e4m3_t * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);

ANET_API void dequantize_row_q2_K(const block_q2_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q3_K(const block_q3_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q4_K(const block_q4_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q5_K(const block_q5_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q6_K(const block_q6_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_q8_K(const block_q8_K * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);

ANET_API void dequantize_row_tq1_0(const block_tq1_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_tq2_0(const block_tq2_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_ptq1_0(const block_ptq1_0 * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);

ANET_API void dequantize_row_iq2_xxs(const block_iq2_xxs * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq2_xs (const block_iq2_xs  * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq2_s  (const block_iq2_s   * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq3_xxs(const block_iq3_xxs * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq1_s  (const block_iq1_s   * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq1_m  (const block_iq1_m   * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq4_nl (const block_iq4_nl  * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq4_xs (const block_iq4_xs  * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);
ANET_API void dequantize_row_iq3_s  (const block_iq3_s   * ANET_RESTRICT x, float * ANET_RESTRICT y, int64_t k);

// Quantization utilizing an importance matrix (a.k.a. "Activation aWare Quantization")
ANET_API size_t quantize_iq2_xxs(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq2_xs (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq2_s  (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq3_xxs(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq1_s  (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq1_m  (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq4_nl (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq4_xs (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_iq3_s  (const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

ANET_API size_t quantize_tq1_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_tq2_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_ptq1_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

ANET_API size_t quantize_q2_K(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q3_K(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q4_K(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q5_K(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q6_K(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q1_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q2_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q4_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q4_1(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q5_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q5_1(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_q8_0(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

ANET_API size_t quantize_mxfp4(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_nvfp4(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
ANET_API size_t quantize_f8_e4m3(const float * ANET_RESTRICT src, void * ANET_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

ANET_API void iq2xs_init_impl(enum anet_type type);
ANET_API void iq2xs_free_impl(enum anet_type type);
ANET_API void iq3xs_init_impl(int grid_size);
ANET_API void iq3xs_free_impl(int grid_size);

#ifdef __cplusplus
}
#endif
