#pragma once

#include "anet.h"

#ifdef __cplusplus
extern "C" {
#endif

struct anet_metal_buffer_id {
    void * metal; // id<MTLBuffer>
    size_t offs;
};

typedef struct anet_metal_device * anet_metal_device_t;

//
// MTLFunctionConstantValues wrapper
//

typedef struct anet_metal_cv * anet_metal_cv_t;

anet_metal_cv_t anet_metal_cv_init(void);
void anet_metal_cv_free(anet_metal_cv_t cv);

void anet_metal_cv_set_int16(anet_metal_cv_t cv, int16_t value, int32_t idx);
void anet_metal_cv_set_int32(anet_metal_cv_t cv, int32_t value, int32_t idx);
void anet_metal_cv_set_bool (anet_metal_cv_t cv, bool    value, int32_t idx);

//
// MTLComputePipelineState wrapper
//

typedef struct anet_metal_pipeline * anet_metal_pipeline_t;

anet_metal_pipeline_t anet_metal_pipeline_init(void);
void anet_metal_pipeline_free(anet_metal_pipeline_t pipeline);

// a collection of pipelines
typedef struct anet_metal_pipelines * anet_metal_pipelines_t;

anet_metal_pipelines_t anet_metal_pipelines_init(void);
void anet_metal_pipelines_free(anet_metal_pipelines_t ppls);

void                  anet_metal_pipelines_add(anet_metal_pipelines_t ppls, const char * name, anet_metal_pipeline_t pipeline);
anet_metal_pipeline_t anet_metal_pipelines_get(anet_metal_pipelines_t ppls, const char * name);

struct anet_metal_pipeline_with_params {
    anet_metal_pipeline_t pipeline;

    int nsg;

    int nr0;
    int nr1;

    size_t smem;

    bool c4;
    bool cnt;
};

int anet_metal_pipeline_max_theads_per_threadgroup(struct anet_metal_pipeline_with_params pipeline);

//
// MTLCommandBuffer wrapper
//

typedef void * anet_metal_cmd_buf_t;

//
// MTLComputeCommandEncoder wrapper
//

typedef struct anet_metal_encoder * anet_metal_encoder_t;

anet_metal_encoder_t anet_metal_encoder_init(anet_metal_cmd_buf_t cmd_buf_raw, bool concurrent);
void anet_metal_encoder_free(anet_metal_encoder_t encoder);

void anet_metal_encoder_debug_group_push(anet_metal_encoder_t encoder, const char * name);
void anet_metal_encoder_debug_group_pop (anet_metal_encoder_t encoder);

void anet_metal_encoder_set_pipeline(anet_metal_encoder_t encoder, struct anet_metal_pipeline_with_params pipeline);

void anet_metal_encoder_set_bytes (anet_metal_encoder_t encoder, void * data, size_t size, int idx);
void anet_metal_encoder_set_buffer(anet_metal_encoder_t encoder, struct anet_metal_buffer_id buffer, int idx);

void anet_metal_encoder_set_threadgroup_memory_size(anet_metal_encoder_t encoder, size_t size, int idx);

void anet_metal_encoder_dispatch_threadgroups(anet_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2);

void anet_metal_encoder_memory_barrier(anet_metal_encoder_t encoder);

void anet_metal_encoder_end_encoding(anet_metal_encoder_t encoder);

//
// MTLLibrary wrapper
//

typedef struct anet_metal_library * anet_metal_library_t;

anet_metal_library_t anet_metal_library_init            (anet_metal_device_t dev);
anet_metal_library_t anet_metal_library_init_from_source(anet_metal_device_t dev, const char * source, bool verbose);

void anet_metal_library_free(anet_metal_library_t lib);

anet_metal_device_t anet_metal_library_get_device(anet_metal_library_t lib);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline    (anet_metal_library_t lib, const char * name);
struct anet_metal_pipeline_with_params anet_metal_library_compile_pipeline(anet_metal_library_t lib, const char * base, const char * name, anet_metal_cv_t cv);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_base              (anet_metal_library_t lib, enum anet_op op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_cpy               (anet_metal_library_t lib, enum anet_type tsrc, enum anet_type tdst);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_cpy_transpose     (anet_metal_library_t lib, enum anet_type tsrc, enum anet_type tdst);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mat_scale     (anet_metal_library_t lib);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_pool_1d           (anet_metal_library_t lib, const struct anet_tensor * op, enum anet_op_pool op_pool);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_pool_2d           (anet_metal_library_t lib, const struct anet_tensor * op, enum anet_op_pool op_pool);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_get_rows          (anet_metal_library_t lib, enum anet_type tsrc);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_set_rows          (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_diag              (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_repeat            (anet_metal_library_t lib, enum anet_type tsrc);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_concat            (anet_metal_library_t lib, enum anet_type tsrc);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_unary             (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_silu_back         (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_glu               (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_sum               (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_sum_rows          (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_cumsum_blk        (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_cumsum_add        (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_tri               (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_soft_max          (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_lightning_indexer (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_top_k_mask        (anet_metal_library_t lib, const struct anet_tensor * op, bool fill, bool has_score, bool has_blocks, bool has_extra, bool vec);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_dsv4_hc           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_ssm_conv          (anet_metal_library_t lib, const struct anet_tensor * op, int32_t nc, bool use_silu);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_ssm_conv_batched  (anet_metal_library_t lib, const struct anet_tensor * op, int ssm_conv_bs, int32_t nc, bool use_silu);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_ssm_scan          (anet_metal_library_t lib, const struct anet_tensor * op, bool tail);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_ssm_scan_ssd_mma  (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_rwkv              (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_gated_delta_net   (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_solve_tri         (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mv_ext        (anet_metal_library_t lib, const struct anet_tensor * op, int nsg, int nxpsg, int r1ptg);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mv_mma        (anet_metal_library_t lib, const struct anet_tensor * op, int nsg, int nt, int rt, bool add);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mv_mma_auto   (anet_metal_library_t lib, const struct anet_tensor * op, bool add);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mm            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mv            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mm_id_map0    (anet_metal_library_t lib, int ne02, int ne20);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mm_id_zero    (anet_metal_library_t lib);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mm_id         (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_mul_mv_id         (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_argmax            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_argmax_part       (anet_metal_library_t lib);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_argmax_final      (anet_metal_library_t lib);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_argsort           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_argsort_merge     (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_fwht              (anet_metal_library_t lib, int n, enum anet_type tsrc);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_top_k             (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_top_k_radix       (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_top_k_merge       (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_topk_moe          (anet_metal_library_t lib, int32_t n_expert, int32_t top_k, bool with_norm, int32_t gating, bool pbias);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_moe_reduce        (anet_metal_library_t lib, int32_t n_expert_used);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_bin               (anet_metal_library_t lib, const struct anet_tensor * op, int32_t n_fuse);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_bin_one           (anet_metal_library_t lib, enum anet_op op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_l2_norm           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_group_norm        (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_norm              (anet_metal_library_t lib, const struct anet_tensor * op, int32_t n_fuse, enum anet_type add_type);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_norm_scale        (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_rope              (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_im2col            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_transpose_1d (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_transpose_2d (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_col2im_1d         (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_snake             (anet_metal_library_t lib, enum anet_type type);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_2d           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_2d_mm        (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_2d_mm_reduce (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_2d_dw        (anet_metal_library_t lib, const struct anet_tensor * op, bool tiled);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_conv_3d           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_upscale           (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_pad               (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_pad_reflect_1d    (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_roll              (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_arange            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_timestep_embedding(anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_opt_step_adamw    (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_opt_step_sgd      (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_memset            (anet_metal_library_t lib, const struct anet_tensor * op);
struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_count_equal       (anet_metal_library_t lib, const struct anet_tensor * op);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_pad(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        bool    has_mask,
        bool    has_rows,
        int32_t ncpsg);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_kv_f16(
        anet_metal_library_t lib,
        const struct anet_tensor * op);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_blk(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        int32_t nqptg,
        int32_t ncpsg);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_tensor(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        bool has_mask,
        bool has_sinks,
        bool has_bias,
        bool has_scap,
        enum anet_type kv_type);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        int32_t nsg,
        enum anet_type kv_type,
        int32_t ns10,
        int32_t ns20);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_rows(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        enum anet_type kv_type);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_vec_idx(
        anet_metal_library_t lib,
        const struct anet_tensor * op);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_vec(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_sparse,
        bool    has_rows,
        int32_t nqpsg,
        int32_t ne,
        int32_t nsg,
        int32_t nwg,
        enum anet_type kv_type,
        int32_t ns10,
        int32_t ns20);

struct anet_metal_pipeline_with_params anet_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        anet_metal_library_t lib,
        const struct anet_tensor * op,
        int32_t dv,
        int32_t nwg);

// MTLResidencySet wrapper

typedef void * anet_metal_rset_t;

// a collection of residency sets (non-owning)
typedef struct anet_metal_rsets * anet_metal_rsets_t;

anet_metal_rsets_t anet_metal_rsets_init(anet_metal_device_t dev);
void anet_metal_rsets_free(anet_metal_rsets_t rsets);

//
// device
//

enum anet_metal_device_id {
    ANET_METAL_DEVICE_GENERIC = 0,

    ANET_METAL_DEVICE_M1,
    ANET_METAL_DEVICE_M1_PRO,
    ANET_METAL_DEVICE_M1_MAX,
    ANET_METAL_DEVICE_M1_ULTRA,
    ANET_METAL_DEVICE_M2,
    ANET_METAL_DEVICE_M2_PRO,
    ANET_METAL_DEVICE_M2_MAX,
    ANET_METAL_DEVICE_M2_ULTRA,
    ANET_METAL_DEVICE_M3,
    ANET_METAL_DEVICE_M3_PRO,
    ANET_METAL_DEVICE_M3_MAX,
    ANET_METAL_DEVICE_M3_ULTRA,
    ANET_METAL_DEVICE_M4,
    ANET_METAL_DEVICE_M4_PRO,
    ANET_METAL_DEVICE_M4_MAX,
    ANET_METAL_DEVICE_M5,
    ANET_METAL_DEVICE_M5_PRO,
    ANET_METAL_DEVICE_M5_MAX,
    ANET_METAL_DEVICE_M5_ULTRA,
    ANET_METAL_DEVICE_A18_PRO,
};

const char * anet_metal_device_id_token(enum anet_metal_device_id id);

struct anet_metal_device_props {
    int device;
    int device_phys;
    int device_virt;
    char name[128];
    char desc[128];

    size_t max_buffer_size;
    size_t max_working_set_size;
    size_t max_theadgroup_memory_size;

    bool has_simdgroup_reduction;
    bool has_simdgroup_mm;
    bool has_unified_memory;
    bool has_bfloat;
    bool has_tensor;
    bool use_residency_sets;
    bool use_shared_buffers;

    enum anet_metal_device_id device_id;
    int gpu_family;

    int op_offload_min_batch_size;
};

typedef struct anet_metal_event * anet_metal_event_t;

void anet_metal_event_encode_signal(anet_metal_event_t ev, anet_metal_cmd_buf_t cmd_buf);
void anet_metal_event_encode_wait  (anet_metal_event_t ev, anet_metal_cmd_buf_t cmd_buf);

anet_metal_device_t anet_metal_device_init(int device, int n_devices);
void anet_metal_device_free(anet_metal_device_t dev);

anet_metal_device_t anet_metal_device_get(int device, int n_devices);

void * anet_metal_device_get_obj  (anet_metal_device_t dev); // id<MTLDevice>
void * anet_metal_device_get_queue(anet_metal_device_t dev); // id<MTLCommandQueue>

anet_metal_library_t anet_metal_device_get_library(anet_metal_device_t dev);

void anet_metal_device_rsets_add(anet_metal_device_t dev, anet_metal_rset_t rset);
void anet_metal_device_rsets_rm (anet_metal_device_t dev, anet_metal_rset_t rset);

void anet_metal_device_rsets_keep_alive(anet_metal_device_t dev);

anet_metal_event_t anet_metal_device_event_init(anet_metal_device_t dev);
void anet_metal_device_event_free(anet_metal_device_t dev, anet_metal_event_t ev);
void anet_metal_device_event_synchronize(anet_metal_device_t dev, anet_metal_event_t ev);

void anet_metal_device_get_memory(anet_metal_device_t dev, size_t * free, size_t * total);
bool anet_metal_device_supports_op(anet_metal_device_t dev, const struct anet_tensor * op);

const struct anet_metal_device_props * anet_metal_device_get_props(anet_metal_device_t dev);

struct anet_metal_fusion_info;

// the device-owned fusion debugging context (NULL unless fusion debugging is enabled)
struct anet_metal_fusion_info * anet_metal_device_get_fusion_info(anet_metal_device_t dev);

//
// device buffers
//

typedef struct anet_metal_buffer * anet_metal_buffer_t;

anet_metal_buffer_t anet_metal_buffer_init(anet_metal_device_t dev, size_t size, bool shared);
anet_metal_buffer_t anet_metal_buffer_map (anet_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size);

void   anet_metal_buffer_free     (anet_metal_buffer_t buf);
void * anet_metal_buffer_get_base (anet_metal_buffer_t buf);
bool   anet_metal_buffer_is_shared(anet_metal_buffer_t buf);

void   anet_metal_buffer_memset_tensor(anet_metal_buffer_t buf, struct anet_tensor * tensor, uint8_t value, size_t offset, size_t size);
void   anet_metal_buffer_set_tensor   (anet_metal_buffer_t buf, struct anet_tensor * tensor, const void * data, size_t offset, size_t size);
void   anet_metal_buffer_get_tensor   (anet_metal_buffer_t buf, const struct anet_tensor * tensor, void * data, size_t offset, size_t size);
void   anet_metal_buffer_set_tensor_n (anet_metal_buffer_t buf, struct anet_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
void   anet_metal_buffer_get_tensor_n (anet_metal_buffer_t buf, const struct anet_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
bool   anet_metal_buffer_cpy_tensor   (anet_metal_buffer_t buf, const struct anet_tensor * src, struct anet_tensor * dst);
bool   anet_metal_buffer_cpy_tensor_n (anet_metal_buffer_t buf, const struct anet_tensor * const * srcs, struct anet_tensor * const * dsts, size_t n_tensors);
void   anet_metal_buffer_clear        (anet_metal_buffer_t buf, uint8_t value);

// finds the Metal buffer that contains the tensor data on the GPU device
// the assumption is that there is 1-to-1 mapping between the host and device memory buffers, so we can find the
// Metal buffer based on the host memory pointer
//
struct anet_metal_buffer_id anet_metal_buffer_get_id(anet_metal_buffer_t buf, const struct anet_tensor * t);

#ifdef __cplusplus
}
#endif
