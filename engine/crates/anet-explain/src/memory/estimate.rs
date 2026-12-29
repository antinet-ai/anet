//! The memory a load takes, derived from the header and the way the
//! pinned the runtime was built (specs/0022): the weights once, the CPU
//! repack copy of every tensor its kernels repack, the key-value and
//! recurrent caches, a bound on the compute buffer and the output buffer,
//! each with the margin MEM-6 states.

use super::layout::{compute_bound, ContextLayout, WindowCells};
use super::serving::{plan_serving_context, ServingContext};
use super::shape::ModelShape;
use crate::errors::MemoryError;
use crate::llm::FlashAttention;
use anet_gguf::{GgufHeader, TensorInfo, TensorType};

/// The margin on top of each reservation (MEM-6): the graph metadata and
/// the allocator's rounding, in hundredths.
pub const MARGIN_PERCENT: u64 = 3;
/// The context the runtime pads its cache to (`lm-context.cpp`).
pub const KV_CELL_PADDING: u64 = 256;
/// `TENSOR_ALIGNMENT`: what every tensor in a CPU buffer is padded to.
pub const TENSOR_ALIGNMENT: u64 = 32;

/// Weights whose matrix multiplication the runtime's CPU backend may repack
/// (`LLM_TENSOR_INFOS`, op `ANET_OP_MUL_MAT`, two-dimensional). A number
/// in a name is written `%d` as the table writes it.
const MUL_MAT_WEIGHTS: &[&str] = &[
    "altup_proj",
    "altup_unembd_proj",
    "blk.%d.altup_correct_coef",
    "blk.%d.altup_predict_coef",
    "blk.%d.altup_router",
    "blk.%d.attn_compressor_gate",
    "blk.%d.attn_compressor_kv",
    "blk.%d.attn_gate",
    "blk.%d.attn_k",
    "blk.%d.attn_k_b",
    "blk.%d.attn_kv",
    "blk.%d.attn_kv_a_mqa",
    "blk.%d.attn_kv_b",
    "blk.%d.attn_output",
    "blk.%d.attn_output_a",
    "blk.%d.attn_output_b",
    "blk.%d.attn_q",
    "blk.%d.attn_q_a",
    "blk.%d.attn_q_b",
    "blk.%d.attn_qkv",
    "blk.%d.attn_v",
    "blk.%d.attn_v_b",
    "blk.%d.channel_mix_key",
    "blk.%d.channel_mix_receptance",
    "blk.%d.channel_mix_value",
    "blk.%d.ffn_down",
    "blk.%d.ffn_down_shexp",
    "blk.%d.ffn_gate",
    "blk.%d.ffn_gate_inp",
    "blk.%d.ffn_gate_inp_shexp",
    "blk.%d.ffn_gate_shexp",
    "blk.%d.ffn_latent_down",
    "blk.%d.ffn_latent_up",
    "blk.%d.ffn_up",
    "blk.%d.ffn_up_shexp",
    "blk.%d.hc_attn_fn",
    "blk.%d.hc_ffn_fn",
    "blk.%d.indexer.attn_k",
    "blk.%d.indexer.attn_q_b",
    "blk.%d.indexer.k_proj",
    "blk.%d.indexer.proj",
    "blk.%d.indexer.q_proj",
    "blk.%d.indexer_compressor_gate",
    "blk.%d.indexer_compressor_kv",
    "blk.%d.inp_gate",
    "blk.%d.laurel_l",
    "blk.%d.laurel_r",
    "blk.%d.nextn.eh_proj",
    "blk.%d.nextn.shared_head_head",
    "blk.%d.proj",
    "blk.%d.shortconv.in_proj",
    "blk.%d.shortconv.out_proj",
    "blk.%d.ssm_alpha",
    "blk.%d.ssm_ba",
    "blk.%d.ssm_beta",
    "blk.%d.ssm_dt",
    "blk.%d.ssm_f_a",
    "blk.%d.ssm_f_b",
    "blk.%d.ssm_g_a",
    "blk.%d.ssm_g_b",
    "blk.%d.ssm_in",
    "blk.%d.ssm_out",
    "blk.%d.ssm_x",
    "blk.%d.time_mix_a1",
    "blk.%d.time_mix_a2",
    "blk.%d.time_mix_decay_w1",
    "blk.%d.time_mix_decay_w2",
    "blk.%d.time_mix_g1",
    "blk.%d.time_mix_g2",
    "blk.%d.time_mix_gate",
    "blk.%d.time_mix_key",
    "blk.%d.time_mix_output",
    "blk.%d.time_mix_receptance",
    "blk.%d.time_mix_v1",
    "blk.%d.time_mix_v2",
    "blk.%d.time_mix_value",
    "blk.%d.time_mix_w1",
    "blk.%d.time_mix_w2",
    "blk.%d.vis_attn_output",
    "blk.%d.vis_attn_qkv",
    "blk.%d.vis_down",
    "blk.%d.vis_gate",
    "blk.%d.vis_up",
    "cls",
    "cls.output",
    "conf_proj",
    "convnext.%d.pw1",
    "convnext.%d.pw2",
    "dec.blk.%d.attn_k",
    "dec.blk.%d.attn_o",
    "dec.blk.%d.attn_q",
    "dec.blk.%d.attn_v",
    "dec.blk.%d.cross_attn_k",
    "dec.blk.%d.cross_attn_o",
    "dec.blk.%d.cross_attn_q",
    "dec.blk.%d.cross_attn_v",
    "dec.blk.%d.ffn_down",
    "dec.blk.%d.ffn_gate",
    "dec.blk.%d.ffn_up",
    "dense_2",
    "dense_3",
    "enc.blk.%d.attn_k",
    "enc.blk.%d.attn_o",
    "enc.blk.%d.attn_q",
    "enc.blk.%d.attn_v",
    "enc.blk.%d.ffn_down",
    "enc.blk.%d.ffn_gate",
    "enc.blk.%d.ffn_up",
    "fc",
    "markov_w2",
    "nextn.post_projection",
    "nextn.pre_projection",
    "output",
    "output_hc_fn",
    "per_layer_model_proj",
    "posnet.%d.attn_k",
    "posnet.%d.attn_output",
    "posnet.%d.attn_q",
    "posnet.%d.attn_v",
];

/// The CPU features anet answers for, which are those the pinned
/// The runtime was compiled with (`anet_cpu_has_*` are `#if defined` on the
/// build's instruction sets, not probes of the running CPU). The repack
/// kernels are chosen by exactly these answers
/// (`anet-cpu/repack.cpp`, `anet_repack_get_optimal_repack_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RepackCpu {
    pub avx2: bool,
    pub avx512: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub matmul_int8: bool,
    pub sve: bool,
    /// `anet_cpu_get_sve_cnt`: the SVE vector length in bytes.
    pub sve_bytes: u32,
    /// The runtime's BLAS device is registered, so a multiply of F16 or
    /// BF16 weights over a batch converts the weight to F32 into a work
    /// buffer the context keeps (specs/0155, ACC-3).
    pub blas: bool,
}

impl RepackCpu {
    pub const NONE: RepackCpu = RepackCpu {
        avx2: false,
        avx512: false,
        neon: false,
        dotprod: false,
        matmul_int8: false,
        sve: false,
        sve_bytes: 0,
        blas: false,
    };

    /// The x86 floor build (specs/0001): AVX2 and nothing above it.
    pub const X86_FLOOR: RepackCpu = RepackCpu {
        avx2: true,
        ..RepackCpu::NONE
    };

    /// An Arm build with the integer matrix-multiply extensions.
    pub const ARM_I8MM: RepackCpu = RepackCpu {
        neon: true,
        dotprod: true,
        matmul_int8: true,
        ..RepackCpu::NONE
    };

    pub fn of_build() -> RepackCpu {
        // Plain C calls into anet's CPU backend that read compile-time
        // constants and one static the backend initialised.
        unsafe {
            RepackCpu {
                avx2: anet_lm_sys::anet_cpu_has_avx2() != 0,
                avx512: anet_lm_sys::anet_cpu_has_avx512() != 0,
                neon: anet_lm_sys::anet_cpu_has_neon() != 0,
                dotprod: anet_lm_sys::anet_cpu_has_dotprod() != 0,
                matmul_int8: anet_lm_sys::anet_cpu_has_matmul_int8() != 0,
                sve: anet_lm_sys::anet_cpu_has_sve() != 0,
                sve_bytes: u32::try_from(anet_lm_sys::anet_cpu_get_sve_cnt()).unwrap_or(0),
                blas: crate::llm::cpu_blas_registered(),
            }
        }
    }

    /// `anet_repack_get_optimal_repack_type` answers with a kernel: whether
    /// a weight of this type and row count is repacked.
    pub fn repacks(&self, anet_type: TensorType, rows: u64) -> bool {
        let by_eight = rows.is_multiple_of(8);
        let by_four = rows.is_multiple_of(4);
        let neon_int8 = self.neon && self.matmul_int8;
        let neon_dot = self.neon && self.dotprod;
        match anet_type {
            TensorType::Q4_0 => {
                ((self.avx2 || (self.sve && self.matmul_int8 && self.sve_bytes == 32)) && by_eight)
                    || (neon_int8 && by_four)
                    || (neon_dot && by_four)
            }
            TensorType::Q4K => (self.avx2 || neon_int8 || neon_dot) && by_eight,
            TensorType::Q2K => self.avx512 && by_eight,
            TensorType::Q5K | TensorType::Q6K => (neon_int8 || neon_dot) && by_eight,
            TensorType::Iq4Nl | TensorType::Mxfp4 => {
                (self.avx2 && by_eight) || (neon_dot && by_four)
            }
            TensorType::Q8_0 => (neon_int8 || neon_dot) && by_four,
            _ => false,
        }
    }
}

/// The matrix-multiplication rank the loader builds the tensor's op with
/// (2 for `MUL_MAT`, 3 for `MUL_MAT_ID`), or none for every other op.
pub fn matmul_rank(tensor_name: &str) -> Option<usize> {
    let base = tensor_name.strip_suffix(".weight")?;
    let pattern: String = base
        .split('.')
        .map(|segment| {
            if !segment.is_empty() && segment.bytes().all(|byte| byte.is_ascii_digit()) {
                "%d"
            } else {
                segment
            }
        })
        .collect::<Vec<&str>>()
        .join(".");
    if MUL_MAT_WEIGHTS.contains(&pattern.as_str()) {
        Some(2)
    } else if anet_gguf::experts::is_expert_weight(tensor_name) {
        // Expert weights (op `ANET_OP_MUL_MAT_ID`), which the repack
        // buffer accepts too.
        Some(3)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMemory {
    /// `lm_model_size`: every tensor once (MEM-2).
    pub weights: u64,
    /// The CPU repack copies, each padded to the tensor alignment (MEM-3).
    pub repack: u64,
    pub repacked_tensors: u32,
    /// The stored bytes of the tensors that are repacked, which a load that
    /// reads the file instead of mapping it never holds besides their
    /// copies (specs/0126, MOE-19).
    pub repacked_source: u64,
    /// The stored bytes of the largest repacked tensor, which a load reads
    /// into a buffer of its own before it is repacked (specs/0163, WHO-2).
    pub largest_repacked: u64,
    /// The part of `repack` that is a tied output's copy (MEM-3).
    pub tied_output_copy: u64,
    /// The BLAS work buffer: the largest F16 or BF16 multiply weight as F32,
    /// which the backend converts into and keeps (specs/0155, ACC-3).
    pub matrix_work: u64,
}

impl ModelMemory {
    pub fn total(&self) -> u64 {
        self.weights + self.repack + self.matrix_work
    }

    pub fn reservation(&self) -> u64 {
        with_margin(self.total())
    }

    /// What a load that reads the file into the runtime's buffers holds:
    /// each tensor once, at its repacked size where it is repacked
    /// (specs/0126, MOE-19). The tied output's copy is a second tensor, so
    /// it stays.
    pub fn held_once(&self) -> u64 {
        self.weights - self.repacked_source + self.repack + self.matrix_work
    }

    /// What a loaded CPU model keeps reserved: each weight once where
    /// something is repacked, since such a load reads the file and lets it
    /// go, and the mapped file otherwise (specs/0163, WHO-2, WHO-3).
    pub fn kept_reservation(&self) -> u64 {
        if self.repack > 0 {
            with_margin(self.held_once())
        } else {
            self.reservation()
        }
    }
}

fn repack_bytes(tensor: &TensorInfo, cpu: &RepackCpu, required_rank: usize) -> Option<u64> {
    if tensor.rank() != required_rank || !cpu.repacks(tensor.anet_type, tensor.ne(1)) {
        return None;
    }
    Some(anet_gguf::pad(tensor.bytes, TENSOR_ALIGNMENT).unwrap_or(u64::MAX))
}

/// MEM-2 and MEM-3 over a parsed header.
pub fn model_memory(
    header: &GgufHeader,
    cpu: &RepackCpu,
    repack_enabled: bool,
) -> Result<ModelMemory, MemoryError> {
    let mut weights = 0u64;
    let mut repack = 0u64;
    let mut repacked_tensors = 0u32;
    let mut repacked_source = 0u64;
    let mut largest_repacked = 0u64;
    let mut matrix_work = 0u64;
    for tensor in &header.tensors {
        weights = weights
            .checked_add(tensor.bytes)
            .ok_or(MemoryError::SizeOverflow)?;
        if cpu.blas {
            matrix_work = matrix_work.max(blas_work_bytes(tensor)?);
        }
        if !repack_enabled {
            continue;
        }
        let copy = matmul_rank(&tensor.name)
            .and_then(|required_rank| repack_bytes(tensor, cpu, required_rank));
        if let Some(bytes) = copy {
            repack = repack.checked_add(bytes).ok_or(MemoryError::SizeOverflow)?;
            repacked_source += tensor.bytes;
            largest_repacked = largest_repacked.max(tensor.bytes);
            repacked_tensors += 1;
        }
    }
    // A model without its own output weight multiplies by the token
    // embedding, which the loader duplicates into the buffer the
    // multiplication wants: a second copy when that is the repack buffer.
    let tied_output_copy = if repack_enabled && header.tensor("output.weight").is_none() {
        header.tensor("token_embd.weight").and_then(|embedding| {
            let copy = repack_bytes(embedding, cpu, 2)?;
            largest_repacked = largest_repacked.max(embedding.bytes);
            Some(copy)
        })
    } else {
        None
    };
    if let Some(bytes) = tied_output_copy {
        repack = repack.checked_add(bytes).ok_or(MemoryError::SizeOverflow)?;
        repacked_tensors += 1;
    }
    Ok(ModelMemory {
        weights,
        repack,
        repacked_tensors,
        repacked_source,
        largest_repacked,
        tied_output_copy: tied_output_copy.unwrap_or(0),
        matrix_work,
    })
}

/// The fewest output rows a weight has for the BLAS backend to take it, as
/// `anet-blas.cpp` decides.
const BLAS_MIN_WEIGHT_ROWS: u64 = 256;

/// What the BLAS backend converts `tensor` into when it multiplies it over
/// a batch: F16 and BF16 multiply weights with enough output rows become
/// F32 (the backend takes no other stored type), 0 for anything else.
fn blas_work_bytes(tensor: &TensorInfo) -> Result<u64, MemoryError> {
    let converted = matches!(tensor.anet_type, TensorType::F16 | TensorType::Bf16)
        && tensor.rank() == 2
        && tensor.ne(1) >= BLAS_MIN_WEIGHT_ROWS
        && matmul_rank(&tensor.name) == Some(2);
    if !converted {
        return Ok(0);
    }
    tensor
        .ne(0)
        .checked_mul(tensor.ne(1))
        .and_then(|elements| elements.checked_mul(4))
        .ok_or(MemoryError::SizeOverflow)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMemory {
    /// The key-value cache (MEM-4).
    pub kv: u64,
    /// The recurrent state (MEM-4).
    pub recurrent: u64,
    /// The compute buffer bound (MEM-5).
    pub compute: u64,
    /// The output buffer (MEM-5).
    pub output: u64,
}

impl ContextMemory {
    pub fn total(&self) -> u64 {
        self.kv + self.recurrent + self.compute + self.output
    }

    pub fn reservation(&self) -> u64 {
        with_margin(self.total())
    }

    /// What the cache alone needs on the device, for the placement check.
    pub fn cache(&self) -> u64 {
        self.kv + self.recurrent
    }
}

/// MEM-4 and MEM-5 for a context made as `layout` says. Its sequences
/// share the cells and the compute buffer, and only the recurrent state and
/// the output buffer exist once for each (specs/0063, PCH-6).
pub fn context_memory(
    shape: &ModelShape,
    layout: &ContextLayout,
) -> Result<ContextMemory, MemoryError> {
    let sequences = u64::from(layout.sequences.get());
    let cells_full = anet_gguf::pad(u64::from(layout.tokens), KV_CELL_PADDING)?;
    let cells_swa = match layout.window_cells {
        WindowCells::WholeContext => cells_full,
        WindowCells::WindowOnly => anet_gguf::pad(
            cells_full.min(u64::from(shape.n_swa) * sequences + u64::from(layout.micro_batch)),
            KV_CELL_PADDING,
        )?,
    };
    let cell_type = super::precision::tensor_type(layout.precision);
    let is_rotated = layout.precision == super::precision::CachePrecision::EightBit;
    let mut kv = 0u64;
    let mut recurrent = 0u64;
    for layer in 0..shape.n_layer {
        if shape.kv_layer(layer) {
            let cells = if shape.is_swa(layer) {
                cells_swa
            } else {
                cells_full
            };
            let heads = u64::from(shape.n_head_kv[layer as usize]);
            let key_row = cell_type.row_size(u64::from(shape.head_k(layer)) * heads)?;
            let value_row = if shape.mla {
                0
            } else {
                cell_type.row_size(u64::from(shape.head_v(layer)) * heads)?
            };
            let index_row = 4 * u64::from(shape.key_index[layer as usize]);
            kv = kv
                .checked_add(
                    (key_row + value_row + index_row)
                        .checked_mul(cells)
                        .ok_or(MemoryError::SizeOverflow)?,
                )
                .ok_or(MemoryError::SizeOverflow)?;
            if is_rotated {
                kv += rotation_bytes(shape, layer);
            }
        }
        if shape.has_memory && shape.is_recurrent(layer) {
            recurrent = recurrent
                .checked_add(4 * (shape.n_embd_r + shape.n_embd_s) * sequences)
                .ok_or(MemoryError::SizeOverflow)?;
        }
    }
    let output = (u64::from(shape.n_vocab) + u64::from(shape.n_embd)) * 4 * sequences;
    Ok(ContextMemory {
        kv,
        recurrent,
        compute: compute_bound(shape, layout)?,
        output,
    })
}

/// The two square tables of 32-bit values by which the runtime turns the
/// keys and the values of a layer before it writes them in eight bits: for
/// the keys as wide as the largest power of two that divides a head, for the
/// values the smallest it uses.
fn rotation_bytes(shape: &ModelShape, layer: u32) -> u64 {
    const SMALLEST_TABLE: u32 = 64;
    let square = |side: u32| 4 * u64::from(side) * u64::from(side);
    let head = shape.head_k(layer);
    let keys = square(1 << head.trailing_zeros().min(u32::BITS - 1));
    if shape.mla {
        keys
    } else {
        keys + square(SMALLEST_TABLE)
    }
}

/// MEM-6: the bytes plus the margin, rounded up.
pub fn with_margin(bytes: u64) -> u64 {
    bytes + bytes.div_ceil(100) * MARGIN_PERCENT
}

/// The micro-batch the chat runtime uses for a context.
pub fn runtime_ubatch(n_ctx: u32) -> u32 {
    n_ctx.min(512)
}

/// Everything a load of the file will reserve (MEM-10), for callers that
/// have no model loaded: the service's listing and the coverage tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadEstimate {
    pub model: ModelMemory,
    pub context: ContextMemory,
}

impl LoadEstimate {
    /// The estimate for a model loaded to serve `serving`.
    pub fn for_header(
        header: &GgufHeader,
        cpu: &RepackCpu,
        repack_enabled: bool,
        serving: ServingContext,
        flash_attention: FlashAttention,
    ) -> Result<LoadEstimate, MemoryError> {
        let shape = ModelShape::from_header(header)?;
        Ok(LoadEstimate {
            model: model_memory(header, cpu, repack_enabled)?,
            context: plan_serving_context(&shape, serving, flash_attention)?.memory,
        })
    }

    pub fn for_file(
        path: &std::path::Path,
        repack_enabled: bool,
        serving: ServingContext,
        flash_attention: FlashAttention,
    ) -> Result<LoadEstimate, MemoryError> {
        LoadEstimate::for_files(&[path], repack_enabled, serving, flash_attention)
    }

    /// The estimate for a model in the weight files `paths`, in order: one
    /// file, or every part of a split model, whose tensors are counted
    /// together (specs/0154, SPL-6).
    pub fn for_files(
        paths: &[&std::path::Path],
        repack_enabled: bool,
        serving: ServingContext,
        flash_attention: FlashAttention,
    ) -> Result<LoadEstimate, MemoryError> {
        let headers = paths
            .iter()
            .map(|path| anet_gguf::read(path))
            .collect::<Result<Vec<_>, _>>()?;
        let header = anet_gguf::split::merge_split_parts(headers)?;
        LoadEstimate::for_header(
            &header,
            &RepackCpu::of_build(),
            repack_enabled,
            serving,
            flash_attention,
        )
    }

    pub fn reservation(&self) -> u64 {
        self.model.reservation() + self.context.reservation()
    }

    /// What the loaded model and its context keep reserved (specs/0163,
    /// WHO-4).
    pub fn kept_reservation(&self) -> u64 {
        self.model.kept_reservation() + self.context.reservation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn chat_memory(
        shape: &ModelShape,
        tokens: u32,
        sequences: u32,
        flash_attention: FlashAttention,
    ) -> ContextMemory {
        let sequences = std::num::NonZeroU32::new(sequences).unwrap();
        context_memory(
            shape,
            &ContextLayout::chat(tokens, sequences, flash_attention),
        )
        .unwrap()
    }

    /// A Gemma 3 1B shape as its header states it: 26 layers, one
    /// key-value head of 256, window 512 every sixth layer dense.
    fn gemma_3_1b() -> ModelShape {
        ModelShape {
            architecture: "gemma3".to_string(),
            context_length: 32_768,
            n_layer: 26,
            n_embd: 1152,
            n_vocab: 262_144,
            n_head: vec![4; 26],
            n_head_kv: vec![1; 26],
            n_ff: vec![6912; 26],
            head_k_full: 256,
            head_v_full: 256,
            head_k_swa: 256,
            head_v_swa: 256,
            n_swa: 512,
            swa_layers: (0..26).map(|layer| layer % 6 < 5).collect(),
            kv_layers_from_start: None,
            mla: false,
            key_index: vec![0; 26],
            recurrent_layers: vec![false; 26],
            n_embd_r: 0,
            n_embd_s: 0,
            has_memory: true,
            kv_on_recurrent_layers: false,
            holds_infill_marks: false,
        }
    }

    /// MEM-4 on the coverage record of gemma-3-1b-it at a context of 2048:
    /// The runtime logged 8 MiB for the 4 dense layers and 44 MiB for the 22
    /// window layers with their cache at full size, as an embedding context
    /// keeps it.
    #[test]
    fn kv_matches_the_gemma_3_record() {
        let layout = ContextLayout {
            window_cells: WindowCells::WholeContext,
            ..ContextLayout::chat(2048, std::num::NonZeroU32::MIN, FlashAttention::On)
        };
        let full = context_memory(&gemma_3_1b(), &layout).unwrap();
        assert_eq!(full.kv, 52 * MIB);
        assert_eq!(full.output, (262_144 + 1152) * 4);
        assert_eq!(full.recurrent, 0);
    }

    /// MEM-4 on the Qwen3 0.6B record: 28 layers, 8 key-value heads of 128,
    /// 224 MiB at 2048; and the context is padded to 256 cells.
    #[test]
    fn kv_matches_the_qwen3_record_and_pads_cells() {
        let shape = ModelShape {
            architecture: "qwen3".to_string(),
            context_length: 40_960,
            n_layer: 28,
            n_embd: 1024,
            n_vocab: 151_936,
            n_head: vec![16; 28],
            n_head_kv: vec![8; 28],
            n_ff: vec![3072; 28],
            head_k_full: 128,
            head_v_full: 128,
            head_k_swa: 128,
            head_v_swa: 128,
            n_swa: 0,
            swa_layers: vec![false; 28],
            kv_layers_from_start: None,
            mla: false,
            key_index: vec![0; 28],
            recurrent_layers: vec![false; 28],
            n_embd_r: 0,
            n_embd_s: 0,
            has_memory: true,
            kv_on_recurrent_layers: false,
            holds_infill_marks: false,
        };
        assert_eq!(
            chat_memory(&shape, 2048, 1, FlashAttention::On).kv,
            224 * MIB
        );
        assert_eq!(
            chat_memory(&shape, 2000, 1, FlashAttention::On).kv,
            224 * MIB
        );
        assert_eq!(
            chat_memory(&shape, 2049, 1, FlashAttention::On).kv,
            252 * MIB
        );
    }

    /// KVC-1: an architecture shown to store no attention scores is counted
    /// without them unless flash attention is off, and any other with them.
    #[test]
    fn attention_scores_are_counted_only_where_they_are_stored() {
        let mut shape = gemma_3_1b();
        let compute = |shape: &ModelShape, flash_attention| {
            chat_memory(shape, 32_768, 1, flash_attention).compute
        };
        let with_floats_per_cell = |floats: u64| 512 * 4 * (262_144 + 32 * 1152 + 32_768 * floats);
        let on_the_cpu = FlashAttention::On;
        let on_a_gpu = FlashAttention::ChosenByRuntime;
        assert_eq!(compute(&shape, on_the_cpu), with_floats_per_cell(1));
        assert_eq!(compute(&shape, on_a_gpu), with_floats_per_cell(2));
        let four_heads_and_masks = with_floats_per_cell(4 + 4);
        assert_eq!(compute(&shape, FlashAttention::Off), four_heads_and_masks);
        shape.architecture = "t5".to_string();
        assert_eq!(compute(&shape, on_the_cpu), with_floats_per_cell(4));
        assert_eq!(compute(&shape, on_a_gpu), with_floats_per_cell(4));
    }

    /// KVC-3: a window layer holds each sequence's window and one
    /// micro-batch, and never more than the context.
    #[test]
    fn window_layers_hold_the_window_of_each_sequence() {
        const FULL_LAYERS: u64 = 4;
        const WINDOW_LAYERS: u64 = 22;
        let bytes_per_cell = |shape: &ModelShape| {
            chat_memory(shape, 2048, 1, FlashAttention::On).kv
                / (FULL_LAYERS * 2048 + WINDOW_LAYERS * 1024)
        };
        let shape = gemma_3_1b();
        assert_eq!(bytes_per_cell(&shape), 1024);
        for (tokens, sequences, window_cells) in [
            (2048, 1, 1024),
            (2048, 2, 1536),
            (2048, 4, 2048),
            (32_768, 1, 1024),
            (32_768, 2, 1536),
            (32_768, 4, 2560),
        ] {
            let kv = chat_memory(&shape, tokens, sequences, FlashAttention::On).kv;
            let cells = FULL_LAYERS * u64::from(tokens) + WINDOW_LAYERS * window_cells;
            assert_eq!(kv, cells * 1024, "{tokens} tokens, {sequences} sequences");
        }
    }

    /// PCH-6: more sequences take their own output rows and recurrent
    /// states, and share everything else.
    #[test]
    fn sequences_share_the_cells_and_the_compute_buffer() {
        let mut shape = gemma_3_1b();
        shape.n_swa = 0;
        let one = chat_memory(&shape, 4096, 1, FlashAttention::On);
        let four = chat_memory(&shape, 4096, 4, FlashAttention::On);
        assert_eq!((four.kv, four.compute), (one.kv, one.compute));
        assert_eq!(four.output, 4 * one.output);
    }

    /// MEM-3: the repack rule per type and CPU, as `repack.cpp` chooses
    /// kernels.
    #[test]
    fn repack_rule_follows_the_build() {
        let x86 = RepackCpu::X86_FLOOR;
        assert!(x86.repacks(TensorType::Q4K, 1024));
        assert!(x86.repacks(TensorType::Q4_0, 8));
        assert!(!x86.repacks(TensorType::Q4_0, 4));
        assert!(!x86.repacks(TensorType::Q6K, 1024));
        assert!(!x86.repacks(TensorType::Q8_0, 1024));
        assert!(!x86.repacks(TensorType::Q2K, 1024));
        assert!(x86.repacks(TensorType::Iq4Nl, 16));
        assert!(x86.repacks(TensorType::Mxfp4, 16));
        let avx512 = RepackCpu {
            avx512: true,
            ..RepackCpu::X86_FLOOR
        };
        assert!(avx512.repacks(TensorType::Q2K, 1024));
        let arm = RepackCpu::ARM_I8MM;
        assert!(arm.repacks(TensorType::Q6K, 1024));
        assert!(arm.repacks(TensorType::Q8_0, 4));
        assert!(arm.repacks(TensorType::Q4_0, 4));
        assert!(!arm.repacks(TensorType::Q5K, 4));
        assert!(!arm.repacks(TensorType::Q2K, 1024));
        assert!(!RepackCpu::NONE.repacks(TensorType::Q4K, 1024));
        assert!(!arm.repacks(TensorType::F16, 1024));
    }

    #[test]
    fn matmul_rank_follows_the_tensor_table() {
        assert_eq!(matmul_rank("blk.12.attn_q.weight"), Some(2));
        assert_eq!(matmul_rank("output.weight"), Some(2));
        assert_eq!(matmul_rank("blk.3.ffn_up_exps.weight"), Some(3));
        assert_eq!(matmul_rank("token_embd.weight"), None);
        assert_eq!(matmul_rank("blk.0.attn_norm.weight"), None);
        assert_eq!(matmul_rank("blk.0.attn_q.bias"), None);
        assert_eq!(matmul_rank("rope_freqs.weight"), None);
        assert_eq!(matmul_rank("per_layer_token_embd.weight"), None);
    }

    #[test]
    fn margin_is_three_percent_rounded_up() {
        assert_eq!(with_margin(100), 103);
        assert_eq!(with_margin(101), 107);
        assert_eq!(with_margin(0), 0);
    }

    /// specs/0163 WHO-2, WHO-4: the buffer the largest repacked tensor is
    /// read through is known, and so is the copy a tied output gets, which
    /// a model with an output weight of its own does not have.
    #[test]
    fn the_read_buffer_and_the_tied_output_s_copy_are_stated() {
        let cpu = RepackCpu::ARM_I8MM;
        let tensor = |name: &str, rows: u64| TensorInfo {
            name: name.to_string(),
            dims: vec![1024, rows],
            anet_type: TensorType::Q8_0,
            offset: 0,
            bytes: 1024 * rows * 34 / 32,
        };
        let header = |tensors: Vec<TensorInfo>| GgufHeader {
            version: 3,
            alignment: 32,
            metadata: Default::default(),
            data_offset: 0,
            data_size: 0,
            tensors,
        };
        let embedding = tensor("token_embd.weight", 4096);
        let layer = tensor("blk.0.ffn_up.weight", 1024);
        let tied = header(vec![embedding.clone(), layer.clone()]);
        let tied = model_memory(&tied, &cpu, true).unwrap();
        assert_eq!(tied.largest_repacked, embedding.bytes);
        assert_eq!(tied.tied_output_copy, embedding.bytes);
        let output = tensor("output.weight", 2048);
        let own = header(vec![embedding, layer, output.clone()]);
        let own = model_memory(&own, &cpu, true).unwrap();
        assert_eq!(own.largest_repacked, output.bytes);
        assert_eq!(own.tied_output_copy, 0);
    }

    /// specs/0163 WHO-2, WHO-3: a load that repacks keeps each weight
    /// once, and one that does not keeps the mapped file.
    #[test]
    fn the_kept_reservation_counts_each_weight_once() {
        let repacking = ModelMemory {
            weights: 1_000 * MIB,
            repack: 700 * MIB,
            repacked_tensors: 100,
            repacked_source: 600 * MIB,
            largest_repacked: 40 * MIB,
            tied_output_copy: 0,
            matrix_work: 0,
        };
        assert_eq!(repacking.kept_reservation(), with_margin(1_100 * MIB));
        let not_repacking = ModelMemory {
            repack: 0,
            repacked_tensors: 0,
            repacked_source: 0,
            ..repacking
        };
        assert_eq!(not_repacking.kept_reservation(), with_margin(1_000 * MIB));
    }
}
