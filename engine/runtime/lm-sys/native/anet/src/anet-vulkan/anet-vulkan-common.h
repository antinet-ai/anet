#pragma once
#include "anet-vulkan-push-constants.h"
#include "anet-vulkan-codegen.h"

inline std::ostream & operator<<(std::ostream & os, vk::Buffer buffer) {
    return os << static_cast<VkBuffer>(buffer);
}

// shared globals
extern anet_backend_buffer_type_i anet_backend_vk_buffer_type_interface;
extern bool vk_memory_logger_enabled;
extern bool vk_perf_logger_enabled;
extern bool vk_perf_logger_concurrent;
extern bool vk_enable_sync_logger;
extern uint32_t vk_perf_logger_frequency;
extern std::string vk_pipeline_stats_filter;
extern void * const vk_ptr_base;
extern vk_instance_t vk_instance;
extern anet_backend_buffer_i anet_backend_vk_buffer_interface;

// instance
vk_device anet_vk_get_device(size_t idx);
DispatchLoaderDynamic & anet_vk_default_dispatcher();
void anet_vk_instance_init();
void anet_vk_init(anet_backend_vk_context * ctx, size_t idx);
int anet_vk_get_device_count();
void anet_vk_get_device_description(int device, char * description, size_t description_size);
bool anet_vk_instance_layer_settings_available();
bool anet_vk_instance_portability_enumeration_ext_available(const std::vector<vk::ExtensionProperties>& instance_extensions);
bool anet_vk_instance_debug_utils_ext_available(const std::vector<vk::ExtensionProperties> & instance_extensions);
bool anet_vk_device_is_supported(const vk::PhysicalDevice & vkdev);
bool anet_vk_khr_cooperative_matrix_support(const vk::PhysicalDeviceProperties& props, const vk::PhysicalDeviceDriverProperties& driver_props, vk_device_architecture arch);
uint32_t anet_vk_intel_shader_core_count(const vk::PhysicalDevice& vkdev);
bool anet_vk_intel_windows_driver_in_range(uint32_t driver_version, uint32_t lower_major, uint32_t lower_minor, uint32_t upper_major, uint32_t upper_minor);

// shaders
struct vk_compiled_shader {
    std::vector<uint32_t> spirv;
    std::string error;
};

vk_compiled_shader anet_vk_compile_variant(size_t size, const char * data, bool optimize, const std::string & epilogue = {}, size_t n_slots = 0);
std::string anet_vk_shader_recipe(const vk_device & device, size_t size, const char * data);
void anet_vk_destroy_pipeline(vk::Device& device, vk_pipeline& pipeline);
vk_fa_tuning_params get_fa_tuning_params(const vk_device& device, uint32_t hsk, uint32_t hsv, uint32_t n_rows, uint32_t n_kv, uint32_t n_kv_heads, anet_type k_type, anet_type v_type, bool f32acc, uint32_t qk_ratio, bool kv_rows, bool allow_flip = true);
vk_fa_pipeline_state get_fa_pipeline_state(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool aligned, bool f32acc, bool use_mask, bool use_mask_opt, bool use_logit_softcap, bool use_sparse, bool use_kv_rows, anet_type k_type, anet_type v_type, uint32_t bias_bins, uint32_t gqa_tok, bool use_fp8);
uint32_t get_subgroup_size(const std::string &pipeline_name, const vk_device_architecture &arch);
void anet_vk_load_shaders(vk_device& device, vk_pipeline requested = nullptr);
bool anet_vk_flash_attn_scalar_shmem_support(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool f32acc, anet_type k_type, anet_type v_type);
bool anet_vk_flash_attn_coopmat_shmem_support(const vk_device& device, const vk_fa_tuning_params& params, uint32_t hsk, uint32_t hsv, bool f32acc, anet_type k_type = ANET_TYPE_F16, anet_type v_type = ANET_TYPE_F16, bool fp8 = false);

// buffers
vk_buffer anet_vk_create_buffer_check(vk_device& device, size_t size, vk::MemoryPropertyFlags req_flags, vk::MemoryPropertyFlags fallback_flags = vk::MemoryPropertyFlags(0));
vk_buffer anet_vk_create_buffer_device(vk_device& device, size_t size);
void anet_vk_destroy_buffer(vk_buffer& buf);
void * anet_vk_host_malloc(size_t size);
void anet_vk_host_free(void * ptr);
void anet_vk_host_get(const vk_device& device, const void * ptr, vk_buffer& buf, size_t& buf_offset);
void anet_vk_ensure_sync_staging_buffer(vk_device& device, size_t size);
void anet_vk_ensure_sync_staging_buffer(anet_backend_vk_context * ctx, size_t size);
bool anet_vk_buffer_write_2d_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging = false);
bool anet_vk_buffer_write_async(vk_context subctx, vk_buffer& dst, size_t offset, const void * src, size_t size, bool sync_staging = false);
void anet_vk_buffer_write_2d(vk_buffer& dst, size_t offset, const void * src, size_t spitch, size_t dpitch, size_t width, size_t height);
void anet_vk_buffer_write(vk_buffer& dst, size_t offset, const void * src, size_t size);
bool anet_vk_buffer_read_2d_async(vk_context subctx, vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height, bool sync_staging = false);
void anet_vk_buffer_read_2d(vk_buffer& src, size_t offset, void * dst, size_t spitch, size_t dpitch, size_t width, size_t height);
void anet_vk_buffer_read(vk_buffer& src, size_t offset, void * dst, size_t size);
void anet_vk_buffer_copy_async(vk_context& ctx, vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size);
void anet_vk_buffer_copy(vk_buffer& dst, size_t dst_offset, vk_buffer& src, size_t src_offset, size_t size);
size_t anet_vk_buffer_write_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging = nullptr, size_t * staging_offset = nullptr);
size_t anet_vk_buffer_read_n_async(vk_context& subctx, const vk_buffer_region * regions, size_t n, vk_buffer * staging = nullptr, size_t * staging_offset = nullptr);
void anet_vk_buffer_copy_n_async(vk_context& subctx, const vk_buffer_copy_region * regions, size_t n);
void anet_vk_buffer_write_n(const vk_buffer_region * regions, size_t n);
void anet_vk_buffer_read_n(const vk_buffer_region * regions, size_t n);
void anet_vk_buffer_copy_n(const vk_buffer_copy_region * regions, size_t n);
void anet_vk_buffer_memset_async(vk_context& ctx, vk_buffer& dst, size_t offset, uint32_t c, size_t size);
void anet_vk_buffer_memset(vk_buffer& dst, size_t offset, uint32_t c, size_t size);
vk_buffer anet_vk_buffer_from_host_ptr(vk_device & device, void * ptr, size_t size);

// pipelines
size_t vk_tensor_offset(const anet_tensor * tensor);
uint32_t get_misalign_bytes(const anet_backend_vk_context * ctx, const anet_tensor * t);
void anet_vk_wait_for_fence(anet_backend_vk_context * ctx);
void anet_pipeline_request_descriptor_sets(anet_backend_vk_context *ctx, vk_pipeline& pipeline, uint32_t n);
void anet_pipeline_allocate_descriptor_sets(anet_backend_vk_context * ctx);
void anet_vk_submit(vk_context& ctx, vk::Fence fence);
uint32_t anet_vk_find_queue_family_index(std::vector<vk::QueueFamilyProperties>& queue_family_props, const vk::QueueFlags& required, const vk::QueueFlags& avoid, int32_t compute_index, uint32_t min_num_queues);
std::unique_ptr<vk_queue> anet_vk_create_queue(vk_device& device, uint32_t queue_family_index, uint32_t queue_index, vk::PipelineStageFlags&& stage_flags, bool transfer_only);
std::unique_ptr<vk_queue> anet_vk_create_aliased_queue(vk_device& device, const std::unique_ptr<vk_queue>& source);
vk_context anet_vk_create_context(anet_backend_vk_context * ctx, vk_command_pool& p);
vk_context anet_vk_create_temporary_context(vk_command_pool& p);
void anet_vk_command_pool_cleanup(vk_device& device, vk_command_pool& p);
void anet_vk_queue_command_pools_cleanup(vk_device& device);
vk_subbuffer anet_vk_subbuffer(const anet_backend_vk_context* ctx, const vk_buffer& buf, size_t offset = 0);
void anet_vk_sync_buffers(anet_backend_vk_context* ctx, vk_context& subctx);
void anet_vk_set_event(vk_context& ctx, vk::Event& event);
void anet_vk_wait_events(vk_context& ctx, std::vector<vk::Event>&& events);
vk_subbuffer anet_vk_tensor_subbuffer(const anet_backend_vk_context * ctx, const anet_tensor * tensor, bool allow_misalign = false);
// creates a pipeline from different SPIR-V, with the same settings as base (spec constants, flags)
vk_pipeline anet_vk_create_pipeline_variant(vk_device & device, const vk_pipeline & base, const std::string & name,
                                            const std::vector<uint32_t> & spirv, uint32_t push_constant_size,
                                            uint32_t parameter_count);
void anet_vk_cmd_label_begin(vk::CommandBuffer buf, const char * name);
void anet_vk_ctx_end(vk_context& ctx);
void anet_vk_ctx_begin(vk_device& device, vk_context& subctx, bool one_time = true);
vk_context anet_vk_get_compute_ctx(anet_backend_vk_context * ctx);
vk_context anet_vk_get_transfer_ctx(anet_backend_vk_context * ctx);
bool anet_vk_submit_transfer_ctx(anet_backend_vk_context * ctx);
size_t anet_vk_align_size(size_t width, size_t align);
void deferred_memcpy(void * dst, const void * src, size_t size, std::vector<vk_staging_memcpy>* memcpys = nullptr);
void deferred_memset(void * dst, uint32_t val, size_t size, std::vector<vk_staging_memset>* memsets = nullptr);

// Weight scale for the bf16-dst matmul variants, which fold the scale into the bf16 store.
// ne0 == 0: no scale, 1: scalar, else per-channel (per expert for mul_mat_id).
// The scale must be contiguous; a view with only an offset is fine.
struct vk_matmul_scale {
    vk_subbuffer sb{};
    uint32_t per_expert = 0; // mul_mat_id only: 1 per-expert, 2 per-channel-per-expert, 0 indexed by row
    uint32_t ne0 = 0;
};

// matmul
struct vk_matmul_fp8_args {
    vk_subbuffer weight_scale{};
    uint32_t stride_a_k = 0;
    uint32_t stride_a_3 = 0;
    uint32_t stride_scale = 0;
    uint32_t stride_scale_expert = 0;
    uint32_t a_index_size = 0;
    bool apply_weight_scale = true;
};

vk_pipeline anet_vk_get_to_fp16(anet_backend_vk_context * ctx, anet_type type);
void anet_vk_matmul(anet_backend_vk_context * ctx, vk_context& subctx, vk_pipeline& pipeline, vk_subbuffer&& a, vk_subbuffer&& b, vk_subbuffer&& d, vk_subbuffer&& split_k_buffer, uint32_t m, uint32_t n, uint32_t k, uint32_t stride_a, uint32_t stride_b, uint32_t stride_d, uint32_t batch_stride_a, uint32_t batch_stride_b, uint32_t batch_stride_d, uint32_t split_k, uint32_t stream_k_groups, uint32_t batch, uint32_t ne02, uint32_t ne12, uint32_t broadcast2, uint32_t broadcast3, uint32_t padded_n, uint64_t b_col_bytes, uint64_t d_col_bytes, anet_type dst_type = ANET_TYPE_F32, const vk_matmul_scale & scale = {}, const vk_matmul_fp8_args & fp8 = {});
bool anet_vk_dim01_contiguous(const anet_tensor * tensor);
vk_pipeline anet_vk_get_cpy_pipeline(anet_backend_vk_context * ctx, const anet_tensor * src, const anet_tensor * dst, anet_type to);
vk_pipeline anet_vk_get_quantize_pipeline(anet_backend_vk_context * ctx, anet_type type, anet_type src_type = ANET_TYPE_F32);
void anet_vk_quantize_q8_1(anet_backend_vk_context * ctx, vk_context& subctx, const vk_subbuffer & in, const vk_subbuffer & out, uint32_t ne, anet_type src_type = ANET_TYPE_F32);
void anet_vk_dsv4_hc_comb(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * mixes, const anet_tensor * scale, const anet_tensor * base, anet_tensor * dst);
void anet_vk_dsv4_hc_pre(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * x, const anet_tensor * weights, anet_tensor * dst);
void anet_vk_dsv4_hc_post(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * x, const anet_tensor * residual, const anet_tensor * post, const anet_tensor * comb, anet_tensor * dst, const anet_tensor * gate_scale_in = nullptr);
void anet_vk_top_k_mask(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_mul_mat(anet_backend_vk_context * ctx, vk_context& subctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_use_mul_mat_vec_id(const anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
// Which shader anet_vk_mul_mat uses for a MUL_MAT node.
enum vk_mul_mat_path {
    VK_MUL_MAT_SPLIT_M,        // A is too large for one binding: matmul over blocks of rows
    VK_MUL_MAT_FWHT,           // A is a Hadamard matrix
    VK_MUL_MAT_VEC_P021,       // mat-vec, 0213-permuted f16 A
    VK_MUL_MAT_VEC_NC,         // mat-vec, non-contiguous f16 A
    VK_MUL_MAT_SMALL_K,        // K <= mul_mat_small_k_max_k and M <= mul_mat_small_k_max_m (_gcn)
    VK_MUL_MAT_VEC_TRANSPOSED, // one output row: B^T*A as a mat-vec
    VK_MUL_MAT_VEC,            // mat-vec (mul_mat_vec*.comp)
    VK_MUL_MAT_MAT,            // matmul
};
vk_mul_mat_path anet_vk_mul_mat_path(const anet_backend_vk_context * ctx, const anet_tensor * dst);
bool anet_vk_mat_vec_folds_weight_scale(const anet_tensor * scale, bool swap_inputs = false);
vk_pipeline anet_vk_mat_vec_pipeline(anet_backend_vk_context * ctx, const anet_tensor * dst, bool swap_inputs, bool & quantize_y);
void anet_vk_mul_mat_id(anet_backend_vk_context * ctx, vk_context& subctx, const struct anet_cgraph * cgraph, int node_idx);

// flash-attn
void anet_vk_flash_attn(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * q, const anet_tensor * k, const anet_tensor * v, const anet_tensor * mask, const anet_tensor * sinks, anet_tensor * dst);

// operators
void anet_vk_cpy_to_contiguous(anet_backend_vk_context * ctx, vk_context& subctx, vk_pipeline pipeline, const anet_tensor * tensor, const vk_subbuffer & in, const vk_subbuffer & out);
bool anet_vk_can_use_fwht(const anet_backend_vk_context * ctx, const anet_tensor * src1, const anet_tensor * dst);
void anet_vk_fwht(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src, anet_tensor * dst);
void anet_vk_get_rows(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_get_rows_back(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_acc(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_multi_add(anet_backend_vk_context * ctx, vk_context& subctx, anet_cgraph * cgraph, int node_idx);
void anet_vk_add(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_out_prod(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_sub(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_mul(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
int anet_vk_unary_mul_op_index(anet_unary_op op);
void anet_vk_unary_mul(anet_backend_vk_context * ctx, vk_context& subctx, const struct anet_cgraph * cgraph, int node_idx);
void anet_vk_div(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_add_id(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * src2, anet_tensor * dst);
void anet_vk_rwkv_wkv6(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_rwkv_wkv7(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_gated_linear_attn(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_lightning_indexer(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_gated_delta_net(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_ssm_scan(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_ssm_conv(anet_backend_vk_context * ctx, vk_context& subctx, const struct anet_cgraph * cgraph, int node_idx);
void anet_vk_opt_step_adamw(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_opt_step_sgd(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * src2, anet_tensor * dst);
void anet_vk_concat(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_upscale(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_scale(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_sqr(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_sqrt(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_add1(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_arange(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_fill(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_sin(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_cos(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_log(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_tri(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_diag(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_clamp(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_pad(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_pad_reflect_1d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_roll(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_repeat(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_repeat_back(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_cpy(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_set_rows(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_silu_back(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_norm(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_group_norm(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
uint32_t anet_vk_rms_partials_size(anet_backend_vk_context * ctx, const anet_tensor *node);
void anet_vk_rms_norm(anet_backend_vk_context * ctx, vk_context& subctx, const struct anet_cgraph * cgraph, int node_idx, float * op_params);
void anet_vk_rms_norm_back(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_l2_norm(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_unary(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_xielu(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_glu(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_soft_max(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * src2, anet_tensor * dst);
void anet_vk_soft_max_back(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_topk_moe(anet_backend_vk_context * ctx, vk_context& subctx, anet_cgraph * cgraph, int node_idx);
void anet_vk_rope(anet_backend_vk_context * ctx, vk_context& subctx, const anet_cgraph * cgraph, int node_idx, bool backprop);
void anet_vk_argsort(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_topk(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_topk_qsa(anet_backend_vk_context * ctx, vk_context& subctx, const anet_cgraph * cgraph, int node_idx);
void anet_vk_sum(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_sum_rows(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_mean(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_cumsum(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_cross_entropy_loss(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_cross_entropy_loss_back(anet_backend_vk_context * ctx, vk_context& subctx, anet_tensor * dst);
void anet_vk_argmax(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_count_equal(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_solve_tri(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_im2col(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_im2col_3d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_timestep_embedding(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_conv_transpose_1d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_col2im_1d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_snake_dispatch_fused(anet_backend_vk_context * ctx, vk_context& subctx, anet_cgraph * cgraph, int node_idx);
void anet_vk_pool_1d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_pool_2d(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
void anet_vk_conv_2d(anet_backend_vk_context * ctx, vk_context & subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_conv_3d(anet_backend_vk_context * ctx, vk_context & subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_conv_2d_dw(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
void anet_vk_leaky_relu(anet_backend_vk_context * ctx, vk_context& subctx, const anet_tensor * src0, anet_tensor * dst);
vk_pipeline anet_vk_op_get_pipeline(anet_backend_vk_context * ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * src2, const anet_tensor * dst, anet_op op);
vk_pipeline anet_vk_add_rms_pipeline(anet_backend_vk_context * ctx, const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * dst);

// graph
void anet_vk_preallocate_buffers(anet_backend_vk_context * ctx, vk_context subctx);
bool anet_vk_build_graph(anet_backend_vk_context * ctx, anet_cgraph * cgraph, int node_idx, anet_tensor *node_begin, int node_idx_begin, bool last_node, bool almost_ready, bool submit);
void anet_vk_compute_forward(anet_backend_vk_context* ctx, anet_cgraph * cgraph, anet_tensor* tensor, int tensor_idx, bool almost_ready);
void anet_vk_graph_cleanup(anet_backend_vk_context * ctx);
void anet_vk_cleanup(anet_backend_vk_context * ctx);
void anet_vk_synchronize(anet_backend_vk_context * ctx);
bool anet_vk_is_empty(anet_tensor * node);
bool anet_vk_can_fuse(const anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx, std::initializer_list<enum anet_op> ops);
bool anet_vk_can_fuse_ssm_conv(const anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx, int num_extra);
bool anet_vk_can_fuse_topk_moe(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx, topk_moe_mode mode);
bool anet_vk_can_fuse_topk_qsa(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_can_fuse_rope_set_rows(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_can_fuse_rms_norm_set_rows(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_can_fuse_snake(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_tensors_overlap(const anet_tensor * a, const anet_tensor * b, bool elementwise);
bool anet_vk_can_fuse_rms_norm_mul_rope(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
uint32_t anet_vk_fuse_multi_add(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_overlaps_unsynced(const anet_tensor * node, const std::vector<const anet_tensor *> & unsynced_nodes);
bool anet_vk_add_rms_partials(anet_backend_vk_context * ctx, const anet_cgraph * cgraph, int node_idx, int n_fused, const vk_epilogue * epilogue, bool & fits);
const std::initializer_list<anet_op> & anet_vk_topk_moe_norm_pattern(const anet_cgraph * cgraph, int node_idx, topk_moe_mode mode, bool plan = false);
bool anet_vk_can_fuse_topk_moe_sigmoid_norm_bias(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int i);
bool anet_vk_can_fuse_topk_moe_sqrt_softplus_norm_bias(anet_backend_vk_context * ctx, const struct anet_cgraph * cgraph, int i);
bool anet_vk_can_fuse_hc_post_gate(const struct anet_cgraph * cgraph, int node_idx);
bool anet_vk_can_fuse_hc_post_sigmoid_gate(const struct anet_cgraph * cgraph, int node_idx);
void anet_vk_graph_optimize(anet_backend_t backend, struct anet_cgraph * graph, struct anet_backend_graph_optimize_params * params);

// backend
bool anet_backend_buffer_is_vk(anet_backend_buffer_t buffer);
void anet_backend_vk_buffer_free_buffer(anet_backend_buffer_t buffer);
void * anet_backend_vk_buffer_get_base(anet_backend_buffer_t buffer);
enum anet_status anet_backend_vk_buffer_init_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor);
void anet_backend_vk_buffer_memset_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, uint8_t value, size_t offset, size_t size);
void anet_backend_vk_buffer_set_tensor(anet_backend_buffer_t buffer, anet_tensor * tensor, const void * data, size_t offset, size_t size);
void anet_backend_vk_buffer_set_tensor_2d(anet_backend_buffer_t buffer, anet_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
void anet_backend_vk_buffer_get_tensor(anet_backend_buffer_t buffer, const anet_tensor * tensor, void * data, size_t offset, size_t size);
void anet_backend_vk_buffer_get_tensor_2d(anet_backend_buffer_t buffer, const anet_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
bool anet_backend_vk_buffer_cpy_tensor(anet_backend_buffer_t buffer, const anet_tensor * src, anet_tensor * dst);
void anet_backend_vk_buffer_set_tensor_n(anet_backend_buffer_t buffer, anet_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
void anet_backend_vk_buffer_get_tensor_n(anet_backend_buffer_t buffer, const anet_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
bool anet_backend_vk_buffer_cpy_tensor_n(anet_backend_buffer_t buffer, const anet_tensor * const * srcs, anet_tensor * const * dsts, size_t n_tensors);
void anet_backend_vk_buffer_clear(anet_backend_buffer_t buffer, uint8_t value);
const char * anet_backend_vk_buffer_type_name(anet_backend_buffer_type_t buft);
anet_backend_buffer_t anet_backend_vk_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft, size_t size);
size_t anet_backend_vk_buffer_type_get_alignment(anet_backend_buffer_type_t buft);
size_t anet_backend_vk_buffer_type_get_max_size(anet_backend_buffer_type_t buft);
size_t anet_backend_vk_buffer_type_get_alloc_size(anet_backend_buffer_type_t buft, const anet_tensor * tensor);
void anet_backend_vk_free(anet_backend_t backend);
anet_backend_buffer_t anet_backend_vk_device_buffer_from_host_ptr(anet_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);
anet_backend_reg_t anet_backend_vk_reg();

// comm
#if !defined(_WIN32)
void * anet_backend_vk_comm_init(anet_backend_t * backends, size_t n_backends);
void anet_backend_vk_comm_free(void * comm_ctx);
bool anet_backend_vk_comm_allreduce_tensor(void * comm_ctx, anet_tensor ** tensors);
#endif

// debug
void anet_vk_count_fusion(const vk_device & device, const char * label);
void * anet_backend_vk_fusion_get(anet_backend_dev_t dev);
void anet_backend_vk_fusion_stats_init(void * finfo);
void anet_backend_vk_fusion_stats_reset(void * finfo);
int anet_backend_vk_fusion_stats_get(void * finfo, const char ** labels, uint64_t * counts, int n);
void anet_backend_vk_fusion_set_enabled(void * finfo, bool enabled);
int64_t anet_vk_get_op_batch_size(const anet_tensor * op);
#ifdef ANET_VULKAN_RUN_TESTS
template <typename X_TYPE, typename Y_TYPE>
void anet_vk_test_matmul(anet_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, int split_k, int shader_size);
void anet_vk_test_dequant(anet_backend_vk_context * ctx, size_t ne, anet_type quant);
void anet_vk_test_dequant_matmul(anet_backend_vk_context * ctx, size_t m, size_t n, size_t k, size_t batch, size_t num_it, size_t split_k, size_t shader_size, anet_type quant, bool mmq = false);
#endif
#ifdef ANET_VULKAN_CHECK_RESULTS
extern size_t vk_skip_checks;
extern size_t vk_output_tensor;
void anet_vk_check_results_0(anet_backend_vk_context * ctx, anet_cgraph * cgraph, int tensor_idx);
void anet_vk_check_results_1(anet_backend_vk_context * ctx, anet_cgraph * cgraph, int tensor_idx);
#endif

// anet-vulkan.cpp (residual)
bool anet_vk_lightning_indexer_k_type_supported(anet_type type);
void anet_vk_print_device_fault_info(const vk_device& device);
uint64_t anet_vk_get_node_flops(const anet_tensor * node);
void anet_vk_print_node_list(const anet_cgraph * cgraph, int start, int end);
void anet_vk_print_device_lost_info(const vk_device& device);
// true the first time, which also logs the loss
bool anet_vk_set_device_lost(const vk_device& device);
size_t anet_vk_tensor_buffer_offset(const anet_backend_vk_context * ctx, const anet_tensor * t);
size_t anet_vk_descriptor_offset(size_t tensor_offset, size_t alignment, size_t type_size);
uint32_t anet_vk_concat_unit_size(anet_type type);
bool anet_vk_concat_supported(const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * dst);

inline void anet_vk_dispatch_pipeline_impl(anet_backend_vk_context* ctx, vk_context& subctx, vk_pipeline& pipeline, vk::ArrayProxy<const vk::DescriptorBufferInfo> descriptor_buffer_infos, const void * push_constants, size_t push_constants_size, std::array<uint32_t, 3> elements) {
    // The pipeline of a generated epilogue takes the epilogue's buffers and push constants after the anchor's.
    if (ctx->epilogue && pipeline == ctx->epilogue->pipeline) {
        vk_epilogue_dispatch_args & args = ctx->epilogue_args;
        anet_vk_codegen_dispatch_args(ctx, push_constants, push_constants_size, descriptor_buffer_infos, *ctx->epilogue, args);
        descriptor_buffer_infos = args.buffers;
        push_constants = push_constant_data(args.push_constants);
        push_constants_size = push_constant_size(args.push_constants);
    }
    const uint32_t wg0 = CEIL_DIV(elements[0], pipeline->wg_denoms[0]);
    const uint32_t wg1 = CEIL_DIV(elements[1], pipeline->wg_denoms[1]);
    const uint32_t wg2 = CEIL_DIV(elements[2], pipeline->wg_denoms[2]);
    VK_LOG_DEBUG("anet_vk_dispatch_pipeline(" << pipeline->name << ", {";
    for (auto& buffer : descriptor_buffer_infos) {
        std::cerr << "(" << buffer.buffer << ", " << buffer.offset << ", " << buffer.range << "), ";
    }
    std::cerr << "}, (" << wg0 << "," << wg1 << "," << wg2 << "))");
    ANET_ASSERT(wg0 <= ctx->device->properties.limits.maxComputeWorkGroupCount[0] &&
                wg1 <= ctx->device->properties.limits.maxComputeWorkGroupCount[1] &&
                wg2 <= ctx->device->properties.limits.maxComputeWorkGroupCount[2]);
    // a capture gets its own descriptor sets, because the shared ones are rewritten by every graph
    std::vector<vk::DescriptorSet> & ds_vec = ctx->active_capture_graph ? ctx->active_capture_graph->resources.descriptor_sets : ctx->descriptor_sets;
    ANET_ASSERT(ctx->descriptor_set_idx < ds_vec.size());
    ANET_ASSERT(descriptor_buffer_infos.size() <= MAX_PARAMETER_COUNT);
    ANET_ASSERT(pipeline->parameter_count == descriptor_buffer_infos.size());
    ANET_ASSERT(pipeline->push_constant_size == push_constants_size);

    const uint32_t descriptor_set_idx = ctx->descriptor_set_idx++;
    vk::DescriptorSet& descriptor_set = ds_vec[descriptor_set_idx];

    // a new buffer can get the handle of a destroyed one, so drop all cached bindings after any destroy
    const uint64_t destroy_count = ctx->device->buffer_destroy_count.load(std::memory_order_acquire);
    if (ctx->descriptor_set_bindings_destroy_count != destroy_count) {
        for (auto & b : ctx->descriptor_set_bindings) {
            b.clear();
        }
        ctx->descriptor_set_bindings_destroy_count = destroy_count;
    }

    // skip the write if this set already has these bindings; a capture's sets are new, so always write them
    std::vector<vk::DescriptorBufferInfo> * bindings = ctx->active_capture_graph ? nullptr : &ctx->descriptor_set_bindings[descriptor_set_idx];
    bool same = bindings && !ctx->device->disable_descriptor_reuse && bindings->size() == descriptor_buffer_infos.size();
    if (same) {
        size_t i = 0;
        for (const vk::DescriptorBufferInfo & info : descriptor_buffer_infos) {
            const vk::DescriptorBufferInfo & prev = (*bindings)[i++];
            if (prev.buffer != info.buffer || prev.offset != info.offset || prev.range != info.range) {
                same = false;
                break;
            }
        }
    }
    if (!same) {
        vk::WriteDescriptorSet write_descriptor_set{ descriptor_set, 0, 0, pipeline->parameter_count, vk::DescriptorType::eStorageBuffer, nullptr, descriptor_buffer_infos.begin() };
        ctx->device->device.updateDescriptorSets({ write_descriptor_set }, {});
        if (bindings) {
            bindings->assign(descriptor_buffer_infos.begin(), descriptor_buffer_infos.end());
        }
    }

    subctx->s->buffer->buf.pushConstants(pipeline->layout, vk::ShaderStageFlagBits::eCompute, 0, push_constants_size, push_constants);
    subctx->s->buffer->buf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline->pipeline);
    subctx->s->buffer->buf.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                pipeline->layout,
                                0,
                                { descriptor_set },
                                {});
    {
        anet_vk_debug_label dbg(subctx, pipeline->name, wg0, wg1, wg2);
        subctx->s->buffer->buf.dispatch(wg0, wg1, wg2);
    }
}

template <typename T>
inline void anet_vk_dispatch_pipeline(anet_backend_vk_context* ctx, vk_context& subctx, vk_pipeline& pipeline, std::initializer_list<vk::DescriptorBufferInfo> const& descriptor_buffer_infos, const T &push_constants, std::array<uint32_t, 3> elements) {
    anet_vk_dispatch_pipeline_impl(ctx, subctx, pipeline, descriptor_buffer_infos, push_constant_data(push_constants),
                                   push_constant_size(push_constants), elements);
}

