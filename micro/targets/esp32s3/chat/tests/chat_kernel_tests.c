/* Host checks of the SIMD Q2 path's layout and arithmetic (specs/0115, SMV-3 to SMV-5, SMV-9):
 *
 *   anet_chat_kernel_tests <model file>
 *
 * The SIMD
 * instructions themselves run only on the ESP32-S3 and are checked there by the diagnostics build;
 * here the planes layout is checked index by index, and the sum the kernel forms from it is
 * checked against anet_chat_matvec_naive on random matrices. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "anet_chat.h"
#include "anet_chat_kernels.h"

static int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static uint32_t random_state = 0x2545F491u;

static uint32_t NextRandom(void) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}

/* Random int8 activations that include both ends of the range. */
static void FillActivations(int8_t *q, int n) {
    for (int i = 0; i < n; i++) q[i] = (int8_t)(NextRandom() & 0xFF);
    if (n > 0) q[0] = -128;
    if (n > 1) q[n - 1] = 127;
}

static void *AlignedZeroed(size_t bytes) {
    const size_t rounded = (bytes + 63) / 64 * 64;
    void *buffer = aligned_alloc(64, rounded == 0 ? 64 : rounded);
    if (buffer == NULL) {
        fprintf(stderr, "out of memory for %zu bytes\n", bytes);
        exit(2);
    }
    memset(buffer, 0, rounded == 0 ? 64 : rounded);
    return buffer;
}

static void PlanesHoldEachColumnOnceAndZeroPastTheEnd(void) {
    const int widths[] = {1, 15, 16, 63, 64, 65, 100, 576, 768, 1024};
    for (size_t w = 0; w < sizeof widths / sizeof widths[0]; w++) {
        const int n = widths[w];
        int8_t *q = AlignedZeroed((size_t)anet_chat_pad20(n));
        int8_t *planes = AlignedZeroed(anet_chat_planes_bytes(n));
        FillActivations(q, n);
        anet_chat_act act;
        memset(&act, 0, sizeof act);
        act.n = n;
        act.n_pad = anet_chat_pad20(n);
        act.q = q;
        act.planes = planes;
        anet_chat_act_build_planes(&act);
        int32_t sum = 0;
        for (int i = 0; i < n; i++) sum += q[i];
        CHECK(act.planes_ready == 1);
        CHECK(act.q_sum == sum);
        CHECK(anet_chat_planes_bytes(n) % 64 == 0 && anet_chat_planes_bytes(n) >= (size_t)n);
        for (size_t index = 0; index < anet_chat_planes_bytes(n); index++) {
            const int block = (int)index / 64, plane = (int)(index % 64) / 16, lane = (int)index % 16;
            const int column = 64 * block + 4 * lane + plane;
            CHECK(planes[index] == (column < n ? q[column] : 0));
        }
        free(q);
        free(planes);
    }
}

static void OnlyWholeSixteenByteQ2RowsAreEligible(void) {
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_Q2, 144) == ANET_CHAT_Q2_SIMD);
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_Q2, 192) == ANET_CHAT_Q2_SIMD);
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_Q2, 148) == 0);
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_Q2, 4) == 0);
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_T158, 144) == 0);
    CHECK(anet_chat_q2_simd_eligible(ANET_CHAT_I8, 144) == 0);
}

/* The kernel's sum, lane by lane as anet_chat_q2_simd.S forms it: plane k of block b meets the
 * codes at bits 2k..2k+1 of the block's 16 row bytes. */
static int32_t PlanesRowSum(const uint8_t *row, const anet_chat_act *act, int blocks) {
    int32_t dot = 0;
    for (int block = 0; block < blocks; block++)
        for (int plane = 0; plane < 4; plane++)
            for (int lane = 0; lane < 16; lane++) {
                const int code = (row[16 * block + lane] >> (2 * plane)) & 3;
                dot += code * act->planes[64 * block + 16 * plane + lane];
            }
    return 2 * dot - 3 * act->q_sum;
}

static void PlanesSumEqualsTheNaiveSumOnRandomMatrices(void) {
    const int row_counts[] = {1, 2, 3, 5, 17, 67};
    for (int cols = 64; cols <= 1024; cols += 64) {
        for (int pad_cut = 0; pad_cut < 2; pad_cut++) {
            /* pad_cut 1: a width just past a 48-column boundary still pads to whole 16-byte rows. */
            const int n = pad_cut ? cols - 13 : cols;
            const int cols_pad = anet_chat_pad16(n);
            if (cols_pad % 64 != 0) continue;
            for (size_t r = 0; r < sizeof row_counts / sizeof row_counts[0]; r++) {
                const int rows = row_counts[r];
                const uint32_t row_bytes = anet_chat_q2_row_bytes(cols_pad);
                uint8_t *data = AlignedZeroed((size_t)rows * row_bytes);
                float *scale = AlignedZeroed((size_t)rows * sizeof(float));
                for (size_t i = 0; i < (size_t)rows * row_bytes; i++) data[i] = (uint8_t)NextRandom();
                for (int i = 0; i < rows; i++) scale[i] = (float)(NextRandom() % 1000 + 1) / 4096.0f;
                anet_chat_tensor tensor = {ANET_CHAT_Q2, rows, n, cols_pad, row_bytes, data, scale, 0};
                int8_t *q = AlignedZeroed((size_t)anet_chat_pad20(n));
                int8_t *planes = AlignedZeroed(anet_chat_planes_bytes(n));
                FillActivations(q, n);
                anet_chat_act act;
                memset(&act, 0, sizeof act);
                act.n = n;
                act.n_pad = anet_chat_pad20(n);
                act.scale = 0.0123f;
                act.q = q;
                act.planes = planes;
                anet_chat_act_build_planes(&act);
                float *expected = AlignedZeroed((size_t)rows * sizeof(float));
                anet_chat_matvec_naive(&tensor, &act, expected, 0, rows);
                for (int row = 0; row < rows; row++) {
                    const int32_t acc = PlanesRowSum(data + (size_t)row * row_bytes, &act, (int)(row_bytes / 16));
                    const float got = (float)acc * scale[row] * act.scale;
                    CHECK(memcmp(&got, &expected[row], sizeof got) == 0);
                }
                free(data);
                free(scale);
                free(q);
                free(planes);
                free(expected);
            }
        }
    }
}

static uint8_t *ReadModel(const char *path, size_t *length) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(file, 0, SEEK_END);
    *length = (size_t)ftell(file);
    fseek(file, 0, SEEK_SET);
    uint8_t *image = AlignedZeroed(*length);
    if (fread(image, 1, *length, file) != *length) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    fclose(file);
    return image;
}

/* SMV-9: a SIMD model whose state supplies planes that are not 16-byte aligned is refused, since
 * the SIMD load would silently round the address down. The host loader never picks the SIMD
 * kernel, so the model is marked as needing planes by hand. */
static void UnalignedPlanesAreRefused(const char *model_path) {
    size_t length = 0;
    uint8_t *image = ReadModel(model_path, &length);
    anet_chat_model model;
    CHECK(anet_chat_model_init(&model, image, length) == 0);
    anet_chat_state state;
    CHECK(anet_chat_state_alloc(&state, &model, 8) == 0);
    model.need_planes = 1;
    model.planes_bytes = anet_chat_planes_bytes(model.h.hidden);
    int8_t *planes = AlignedZeroed(model.planes_bytes + 16);
    state.planes = planes + 1;
    CHECK(anet_chat_forward(&model, &state, 1, 0) == ANET_CHAT_ERR_UNSUPPORTED);
    state.planes = planes;
    CHECK(anet_chat_forward(&model, &state, 1, 0) == 0);
    state.planes = NULL;
    anet_chat_state_free(&state);
    free(planes);
    free(image);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: anet_chat_kernel_tests <model file>\n");
        return 2;
    }
    PlanesHoldEachColumnOnceAndZeroPastTheEnd();
    OnlyWholeSixteenByteQ2RowsAreEligible();
    PlanesSumEqualsTheNaiveSumOnRandomMatrices();
    UnalignedPlanesAreRefused(argv[1]);
    printf("%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
