// int32_t anet_chat_q2_simd_dot(const uint8_t* row,     // a2: 16-byte aligned Q2 codes
//                               const int8_t*  planes,  // a3: 16-byte aligned activation planes
//                               int            blocks); // a4: row bytes / 16, at least 1
//
// Returns the exact sum over the row of c * x, with c the 2-bit code (0..3) and x the int8
// activation of the same column. Sixteen row bytes hold 64 codes, byte j holding columns 4j..4j+3
// at bits 0, 2, 4 and 6. Masking with 0x03 and shifting each 32-bit lane right by 2 three times
// gives four vectors whose lane j is the code of column 4j + k; anet_chat_act_build_planes stores
// the activations as the matching four 16-byte planes per 64 columns. Bits a lane shift carries
// down from the next byte land above bit 1 and are masked off.
//
// ACCX is 40 bits and the largest row sum is 1024 * 3 * 128, so the low 32 bits read back with
// rur.accx_0 are the exact signed sum. ESP-IDF saves the PIE registers per task, and each core
// runs one chat task, so ACCX and the Q registers are never shared mid-row. SAR is set once per
// call; nothing in the loop changes it.

    .section .rodata
    .align  4
.Lcode_mask:
    .byte   0x03

    .section .iram1.anet_chat_q2_simd, "ax"
    .align  4
    .global anet_chat_q2_simd_dot
    .type   anet_chat_q2_simd_dot, @function
anet_chat_q2_simd_dot:
    entry   a1, 32
    movi    a8, .Lcode_mask
    ee.vldbc.8 q7, a8
    ssai    2
    ee.zero.accx
    loopgtz a4, .Lblocks_end
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q4, a3, 16
    ee.andq     q1, q0, q7
    ee.vsr.32   q0, q0
    ee.andq     q2, q0, q7
    ee.vsr.32   q0, q0
    ee.vmulas.s8.accx.ld.ip q4, a3, 16, q1, q4
    ee.andq     q3, q0, q7
    ee.vsr.32   q0, q0
    ee.vmulas.s8.accx.ld.ip q4, a3, 16, q2, q4
    ee.andq     q0, q0, q7
    ee.vmulas.s8.accx.ld.ip q4, a3, 16, q3, q4
    ee.vmulas.s8.accx q0, q4
.Lblocks_end:
    nop
    nop
    rur.accx_0  a2
    retw.n
    .size   anet_chat_q2_simd_dot, . - anet_chat_q2_simd_dot
