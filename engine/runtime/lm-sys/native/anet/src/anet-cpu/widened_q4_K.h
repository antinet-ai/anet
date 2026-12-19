#pragma once

// Multiplying many input rows against repacked Q4_K weights (specs/0131).
//
// The four-row Q4_K kernel splits every weight byte into two 4-bit values,
// applies the 6-bit scale of each sub-block of 32 values and corrects for the
// sub-block's minimum, again for every four input rows. When a step holds many
// rows it is cheaper to turn a band of weights into plain signed bytes once,
// with one scale for each row and block of 256 values, and to multiply every
// input row against those bytes with dot products alone.
//
// A widened byte is the weight's value rounded to one step in 127 of the
// largest magnitude in its row and block, so results differ from the Q4_K
// kernel's by that rounding (at most 0.625 of a step for each weight).

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

#define ANET_WIDENED_Q4_K 1

#include "anet-impl.h"
#include "repack.h"
#include "simd-mappings.h"

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace anet::cpu::widened {

constexpr int values_in_block     = QK_K;
constexpr int values_in_sub_block = 32;
constexpr int sub_blocks_in_block = 8;
constexpr int rows_in_group       = 8;
constexpr int bytes_interleaved   = 4;
constexpr int fraction_bits       = 6;

// Weight rows widened together. Sixteen rows of a few thousand values stay in
// the processor's nearest cache while every input row passes over them.
constexpr int64_t rows_in_band = 16;

// A band is widened only when at least this many input rows will be multiplied
// against it; below it the conversion costs more than it saves.
constexpr int64_t fewest_input_rows = 48;

// The widened rows of one band, kept by the thread that multiplies against them.
struct widened_band {
    std::vector<int8_t> values;
    std::vector<float>  scales;

    void fit(int64_t n_blocks) {
        const size_t n_scales = (size_t) (rows_in_band * n_blocks);
        if (scales.size() < n_scales) {
            scales.resize(n_scales);
            values.resize(n_scales * values_in_block);
        }
    }
};

struct sub_block_range {
    float lowest;
    float step;
};

// The 6-bit scale and minimum of one sub-block of one row, out of the packing
// the repacked block keeps for its eight rows.
static inline void scale_and_minimum(const block_q4_Kx8 & block, int row, int sub_block, uint8_t & scale, uint8_t & minimum) {
    const uint8_t * packed = block.scales + (sub_block / 4) * 48 + (sub_block % 4) * 12;
    if (row < 4) {
        scale   = packed[row] & 63;
        minimum = packed[4 + row] & 63;
        return;
    }
    const int upper_row = row - 4;
    scale   = (packed[8 + upper_row] & 15) | ((packed[upper_row] >> 2) & 48);
    minimum = (packed[8 + upper_row] >> 4) | ((packed[4 + upper_row] >> 2) & 48);
}

// One row of one repacked block: 256 signed bytes and the scale that turns
// them back into the weights' values.
static inline void widen_row_of_block(const block_q4_Kx8 & block, int row, int8_t * values, float & scale_of_values) {
    const float d    = ANET_CPU_FP16_TO_FP32(block.d[row]);
    const float dmin = ANET_CPU_FP16_TO_FP32(block.dmin[row]);

    sub_block_range ranges[sub_blocks_in_block];
    float           largest = 0.0f;
    for (int sub_block = 0; sub_block < sub_blocks_in_block; sub_block++) {
        uint8_t scale, minimum;
        scale_and_minimum(block, row, sub_block, scale, minimum);
        ranges[sub_block].lowest = -dmin * minimum;
        ranges[sub_block].step   = d * scale;
        const float highest      = ranges[sub_block].lowest + 15.0f * ranges[sub_block].step;
        largest                  = fmaxf(largest, fmaxf(fabsf(ranges[sub_block].lowest), fabsf(highest)));
    }

    if (!(largest > 0.0f) || !std::isfinite(largest)) {
        memset(values, 0, values_in_block);
        scale_of_values = 0.0f;
        return;
    }
    scale_of_values            = largest / 127.0f;
    const float steps_per_unit = (float) (1 << fraction_bits) / scale_of_values;

    const uint8x16_t low_four_bits = vdupq_n_u8(0x0f);
    for (int pair = 0; pair < sub_blocks_in_block / 2; pair++) {
        // The row's 32 bytes of this pair of sub-blocks lie four at a time
        // among the bytes of the other seven rows.
        uint8_t packed[values_in_sub_block];
        for (int chunk = 0; chunk < values_in_sub_block / bytes_interleaved; chunk++) {
            const int chunk_of_row = pair * (values_in_sub_block / bytes_interleaved) + chunk;
            memcpy(packed + chunk * bytes_interleaved,
                   block.qs + (chunk_of_row * rows_in_group + row) * bytes_interleaved, bytes_interleaved);
        }
        for (int nibble = 0; nibble < 2; nibble++) {
            const sub_block_range & range    = ranges[pair * 2 + nibble];
            const int16_t           multiply = (int16_t) lroundf(range.step * steps_per_unit);
            const int16x8_t         add      = vdupq_n_s16((int16_t) lroundf(range.lowest * steps_per_unit));
            int8_t *                out      = values + (pair * 2 + nibble) * values_in_sub_block;
            for (int half = 0; half < 2; half++) {
                const uint8x16_t bytes = vld1q_u8(packed + half * 16);
                const uint8x16_t four_bit = nibble == 0 ? vandq_u8(bytes, low_four_bits) : vshrq_n_u8(bytes, 4);
                const int16x8_t  first  = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(four_bit)));
                const int16x8_t  second = vreinterpretq_s16_u16(vmovl_high_u8(four_bit));
                const int16x8_t  first_scaled  = vrshrq_n_s16(vmlaq_n_s16(add, first, multiply), fraction_bits);
                const int16x8_t  second_scaled = vrshrq_n_s16(vmlaq_n_s16(add, second, multiply), fraction_bits);
                vst1q_s8(out + half * 16, vcombine_s8(vqmovn_s16(first_scaled), vqmovn_s16(second_scaled)));
            }
        }
    }
}

// Widens `n_rows` weight rows (a multiple of eight) that start at a group of
// eight. `values` takes n_rows * n_blocks * 256 bytes, row after row, and
// `scales` n_rows * n_blocks floats.
static inline void widen_band(const block_q4_Kx8 * groups, int64_t n_rows, int64_t n_blocks, int8_t * values, float * scales) {
    for (int64_t row = 0; row < n_rows; row++) {
        const block_q4_Kx8 * blocks_of_group = groups + (row / rows_in_group) * n_blocks;
        for (int64_t block = 0; block < n_blocks; block++) {
            widen_row_of_block(blocks_of_group[block], (int) (row % rows_in_group),
                               values + (row * n_blocks + block) * values_in_block, scales[row * n_blocks + block]);
        }
    }
}

#define ANET_WIDENED_FOUR_ROWS(sum, weights, inputs_0, inputs_1, inputs_2, inputs_3) \
    sum = vdotq_laneq_s32(sum, inputs_0, weights, 0);                               \
    sum = vdotq_laneq_s32(sum, inputs_1, weights, 1);                               \
    sum = vdotq_laneq_s32(sum, inputs_2, weights, 2);                               \
    sum = vdotq_laneq_s32(sum, inputs_3, weights, 3);

// Multiplies eight input rows, held as two groups of four interleaved rows,
// against `n_weight_rows` widened rows (a multiple of four). The result for
// input row m of the first group and weight row x goes to
// out[m * out_stride + x], and for the second group to out[(4 + m) * out_stride + x].
static inline void multiply_eight_rows(int64_t n_blocks, float * out, size_t out_stride, const int8_t * values,
                                       const float * scales, const block_q8_Kx4 * first_inputs,
                                       const block_q8_Kx4 * second_inputs, int64_t n_weight_rows) {
    const size_t row_bytes = (size_t) n_blocks * values_in_block;
    for (int64_t x = 0; x < n_weight_rows; x += 4) {
        const int8_t * row_0 = values + (size_t) (x + 0) * row_bytes;
        const int8_t * row_1 = values + (size_t) (x + 1) * row_bytes;
        const int8_t * row_2 = values + (size_t) (x + 2) * row_bytes;
        const int8_t * row_3 = values + (size_t) (x + 3) * row_bytes;

        float32x4_t result[8];
        for (int i = 0; i < 8; i++) {
            result[i] = vdupq_n_f32(0.0f);
        }
        for (int64_t block = 0; block < n_blocks; block++) {
            int32x4_t sum[8];
            for (int i = 0; i < 8; i++) {
                sum[i] = vdupq_n_s32(0);
            }
            const int8_t * first  = first_inputs[block].qs;
            const int8_t * second = second_inputs[block].qs;
            const size_t   at     = (size_t) block * values_in_block;
            for (int column = 0; column < values_in_block; column += 16) {
                const int8x16_t weights_0 = vld1q_s8(row_0 + at + column);
                const int8x16_t weights_1 = vld1q_s8(row_1 + at + column);
                const int8x16_t weights_2 = vld1q_s8(row_2 + at + column);
                const int8x16_t weights_3 = vld1q_s8(row_3 + at + column);
                const int8x16_t a0 = vld1q_s8(first + column * 4);
                const int8x16_t a1 = vld1q_s8(first + column * 4 + 16);
                const int8x16_t a2 = vld1q_s8(first + column * 4 + 32);
                const int8x16_t a3 = vld1q_s8(first + column * 4 + 48);
                const int8x16_t b0 = vld1q_s8(second + column * 4);
                const int8x16_t b1 = vld1q_s8(second + column * 4 + 16);
                const int8x16_t b2 = vld1q_s8(second + column * 4 + 32);
                const int8x16_t b3 = vld1q_s8(second + column * 4 + 48);
                ANET_WIDENED_FOUR_ROWS(sum[0], weights_0, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[1], weights_1, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[2], weights_2, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[3], weights_3, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[4], weights_0, b0, b1, b2, b3)
                ANET_WIDENED_FOUR_ROWS(sum[5], weights_1, b0, b1, b2, b3)
                ANET_WIDENED_FOUR_ROWS(sum[6], weights_2, b0, b1, b2, b3)
                ANET_WIDENED_FOUR_ROWS(sum[7], weights_3, b0, b1, b2, b3)
            }
            const float32x4_t first_scales  = vld1q_f32(first_inputs[block].d);
            const float32x4_t second_scales = vld1q_f32(second_inputs[block].d);
            for (int k = 0; k < 4; k++) {
                const float scale = scales[(x + k) * n_blocks + block];
                result[k]     = vfmaq_f32(result[k], vcvtq_f32_s32(sum[k]), vmulq_n_f32(first_scales, scale));
                result[4 + k] = vfmaq_f32(result[4 + k], vcvtq_f32_s32(sum[4 + k]), vmulq_n_f32(second_scales, scale));
            }
        }
        for (int k = 0; k < 4; k++) {
            float of_first[4], of_second[4];
            vst1q_f32(of_first, result[k]);
            vst1q_f32(of_second, result[4 + k]);
            for (int m = 0; m < 4; m++) {
                out[m * out_stride + x + k]       = of_first[m];
                out[(4 + m) * out_stride + x + k] = of_second[m];
            }
        }
    }
}

// The same for one group of four input rows: the result for input row m and
// weight row x goes to out[m * out_stride + x].
static inline void multiply_four_rows(int64_t n_blocks, float * out, size_t out_stride, const int8_t * values,
                                      const float * scales, const block_q8_Kx4 * inputs, int64_t n_weight_rows) {
    const size_t row_bytes = (size_t) n_blocks * values_in_block;
    for (int64_t x = 0; x < n_weight_rows; x += 4) {
        const int8_t * row_0 = values + (size_t) (x + 0) * row_bytes;
        const int8_t * row_1 = values + (size_t) (x + 1) * row_bytes;
        const int8_t * row_2 = values + (size_t) (x + 2) * row_bytes;
        const int8_t * row_3 = values + (size_t) (x + 3) * row_bytes;

        float32x4_t result[4];
        for (int i = 0; i < 4; i++) {
            result[i] = vdupq_n_f32(0.0f);
        }
        for (int64_t block = 0; block < n_blocks; block++) {
            int32x4_t sum[4];
            for (int i = 0; i < 4; i++) {
                sum[i] = vdupq_n_s32(0);
            }
            const int8_t * input = inputs[block].qs;
            const size_t   at    = (size_t) block * values_in_block;
            for (int column = 0; column < values_in_block; column += 16) {
                const int8x16_t a0 = vld1q_s8(input + column * 4);
                const int8x16_t a1 = vld1q_s8(input + column * 4 + 16);
                const int8x16_t a2 = vld1q_s8(input + column * 4 + 32);
                const int8x16_t a3 = vld1q_s8(input + column * 4 + 48);
                const int8x16_t weights_0 = vld1q_s8(row_0 + at + column);
                const int8x16_t weights_1 = vld1q_s8(row_1 + at + column);
                const int8x16_t weights_2 = vld1q_s8(row_2 + at + column);
                const int8x16_t weights_3 = vld1q_s8(row_3 + at + column);
                ANET_WIDENED_FOUR_ROWS(sum[0], weights_0, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[1], weights_1, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[2], weights_2, a0, a1, a2, a3)
                ANET_WIDENED_FOUR_ROWS(sum[3], weights_3, a0, a1, a2, a3)
            }
            const float32x4_t input_scales = vld1q_f32(inputs[block].d);
            for (int k = 0; k < 4; k++) {
                result[k] = vfmaq_f32(result[k], vcvtq_f32_s32(sum[k]),
                                      vmulq_n_f32(input_scales, scales[(x + k) * n_blocks + block]));
            }
        }
        for (int k = 0; k < 4; k++) {
            float of_rows[4];
            vst1q_f32(of_rows, result[k]);
            for (int m = 0; m < 4; m++) {
                out[m * out_stride + x + k] = of_rows[m];
            }
        }
    }
}

#undef ANET_WIDENED_FOUR_ROWS

}  // namespace anet::cpu::widened

#endif  // ARM with dot products
