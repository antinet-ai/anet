//! Whether a chat context keeps its attention cells in full precision or
//! in eight bits (specs/0173, KVC-6 to KVC-9 and KVC-14).

use anet_lm::context::params::KvCacheType;
pub use anet_trust::CachePrecision;
use anet_trust::CachePrecisionSetting;
use serde::{Deserialize, Serialize};

use super::{ContextLayout, ModelShape, CUDA_BACKEND};
use crate::errors::MemoryError;
use crate::measure::{CellStorage, MeasureError, Which};

/// The architectures for which eight-bit cells were compared with full
/// ones (specs/0173, KVC-7). A comparison is what counts here, and nothing
/// the runtime could state.
const CHECKED_WITH_EIGHT_BITS: &[&str] = &[
    "gemma3",
    "gpt-oss",
    "granite",
    "granitemoe",
    "lfm2",
    "lfm2moe",
    "llama",
    "phi3",
    "qwen2",
    "qwen3",
    "qwen35",
    "qwen3vl",
];

/// A short context, by which the runtime is asked whether it rotates the
/// heads of a model before it stores them in eight bits.
const PROBE_TOKENS: u32 = 512;

pub(crate) fn cell_type(precision: CachePrecision) -> KvCacheType {
    match precision {
        CachePrecision::Full => KvCacheType::F16,
        CachePrecision::EightBit => KvCacheType::Q8_0,
    }
}

/// Why a load keeps its cells at the precision it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionReason {
    /// The site's setting asks for this precision.
    Setting,
    FitsInFull,
    /// Only eight-bit cells fit.
    NeededToFit,
    FitsInNeither,
    /// No measurement allows eight-bit cells for this kind of model.
    KindNotMeasured,
    HeadSize,
    LatentAttention,
    Architecture,
    NoAttentionCells,
    Drafter,
    Backend,
}

impl PrecisionReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Setting => "setting",
            Self::FitsInFull => "fits_in_full",
            Self::NeededToFit => "needed_to_fit",
            Self::FitsInNeither => "fits_in_neither",
            Self::KindNotMeasured => "kind_not_measured",
            Self::HeadSize => "head_size",
            Self::LatentAttention => "latent_attention",
            Self::Architecture => "architecture",
            Self::NoAttentionCells => "no_attention_cells",
            Self::Drafter => "drafter",
            Self::Backend => "backend",
        }
    }

    pub fn sentence(self) -> &'static str {
        match self {
            Self::Setting => "the setting serve.cache_precision asks for it",
            Self::FitsInFull => "the model fits in full precision",
            Self::NeededToFit => "the model fits only with eight-bit cells",
            Self::FitsInNeither => "the model fits in neither precision",
            Self::KindNotMeasured => {
                "eight-bit cells have not passed the measurement for this kind of model"
            }
            Self::HeadSize => "the size of its attention heads is not a multiple of 64",
            Self::LatentAttention => "its latent attention has a cache of another form",
            Self::Architecture => {
                "eight-bit cells have not been checked for this model's architecture"
            }
            Self::NoAttentionCells => "the model has no attention cells",
            Self::Drafter => "the model carries a drafter",
            Self::Backend => {
                "eight-bit cells have not been shown to pass on faulty values on this device"
            }
        }
    }
}

/// The precision a load was given, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheChoice {
    pub precision: CachePrecision,
    pub reason: PrecisionReason,
}

impl CacheChoice {
    /// For a caller whose cache is always in full precision.
    pub const FULL: Self = Self::full(PrecisionReason::Setting);

    pub const fn full(reason: PrecisionReason) -> Self {
        Self {
            precision: CachePrecision::Full,
            reason,
        }
    }

    pub const fn eight_bit(reason: PrecisionReason) -> Self {
        Self {
            precision: CachePrecision::EightBit,
            reason,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    Dense,
    SlidingWindow,
    /// Attention beside recurrent layers.
    Hybrid,
}

/// What a measurement of eight-bit cells speaks for (KVC-14).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelKind {
    pub attention: AttentionKind,
    pub has_experts: bool,
}

impl ModelKind {
    pub fn of(shape: &ModelShape, has_experts: bool) -> Self {
        let attention = if shape.has_recurrent_layers() {
            AttentionKind::Hybrid
        } else if shape.has_window_layers() {
            AttentionKind::SlidingWindow
        } else {
            AttentionKind::Dense
        };
        Self {
            attention,
            has_experts,
        }
    }
}

/// A kind of model whose measurement passed, with the digest of the record
/// of the model that stands for it.
pub struct MeasuredKind {
    pub kind: ModelKind,
    pub record_sha256: &'static str,
}

/// The kinds `automatic` may give eight-bit cells (KVC-14). A kind enters
/// with its record in `specs/0173-kv-cache-compression/results/`.
pub const MEASURED_KINDS: &[MeasuredKind] = &[];

/// The backends on which a test showed that a key or value that is not a
/// number still makes the scores so after it was stored in eight bits
/// (KVC-18), as the runtime names them.
const BACKENDS_THAT_PASS_ON_FAULTS: &[&str] = &[CPU_BACKEND, METAL_BACKEND, CUDA_BACKEND];

pub const CPU_BACKEND: &str = "CPU";
const METAL_BACKEND: &str = "MTL";

pub(crate) fn passes_on_faults(backend: &str) -> bool {
    BACKENDS_THAT_PASS_ON_FAULTS.contains(&backend)
}

/// What keeps a chat model in full precision whatever the setting says
/// (KVC-7), if anything does. `backend` is unknown to a listing for a
/// card.
pub fn need_for_full_precision(
    shape: &ModelShape,
    backend: Option<&str>,
) -> Result<Option<PrecisionReason>, MemoryError> {
    let reason = match shape.cells() {
        CellStorage::None => Some(PrecisionReason::NoAttentionCells),
        CellStorage::KeysOnly => Some(PrecisionReason::LatentAttention),
        CellStorage::Undescribed => Some(PrecisionReason::Architecture),
        CellStorage::KeysAndValues { .. }
            if !CHECKED_WITH_EIGHT_BITS.contains(&shape.architecture.as_str()) =>
        {
            Some(PrecisionReason::Architecture)
        }
        CellStorage::KeysAndValues { .. } if !rotates_eight_bits(shape)? => {
            Some(PrecisionReason::HeadSize)
        }
        CellStorage::KeysAndValues { .. } => backend
            .filter(|name| !passes_on_faults(name))
            .map(|_| PrecisionReason::Backend),
    };
    Ok(reason)
}

/// Whether the runtime rotates every key and value before it stores them in
/// eight bits. It does so for heads of some sizes only, and makes no such
/// context for the others.
fn rotates_eight_bits(shape: &ModelShape) -> Result<bool, MemoryError> {
    let layout = ContextLayout::chat(
        PROBE_TOKENS,
        std::num::NonZeroU32::MIN,
        shape.place().flash_attention(),
    )
    .with_precision(CachePrecision::EightBit);
    match shape.cells_of(&layout) {
        Ok(cells) => Ok(cells == CellStorage::KeysAndValues { rotated: true }),
        Err(MemoryError::NotMeasured(MeasureError::Refused {
            which: Which::Context,
            ..
        })) => Ok(false),
        Err(error) => Err(error),
    }
}

/// The precision of a load (KVC-6). `fits` answers whether the load passes
/// the checks of KVC-8 at a precision; it is asked only where the answer
/// matters.
pub fn choose_precision<E>(
    setting: CachePrecisionSetting,
    kind: ModelKind,
    need_for_full: Option<PrecisionReason>,
    fits: impl Fn(CachePrecision) -> Result<bool, E>,
) -> Result<CacheChoice, E> {
    choose_among(MEASURED_KINDS, setting, kind, need_for_full, fits)
}

pub(crate) fn choose_among<E>(
    measured: &[MeasuredKind],
    setting: CachePrecisionSetting,
    kind: ModelKind,
    need_for_full: Option<PrecisionReason>,
    fits: impl Fn(CachePrecision) -> Result<bool, E>,
) -> Result<CacheChoice, E> {
    match setting {
        CachePrecisionSetting::Full => Ok(CacheChoice::FULL),
        CachePrecisionSetting::EightBit => Ok(match need_for_full {
            Some(reason) => CacheChoice::full(reason),
            None => CacheChoice::eight_bit(PrecisionReason::Setting),
        }),
        CachePrecisionSetting::Automatic => {
            if fits(CachePrecision::Full)? {
                return Ok(CacheChoice::full(PrecisionReason::FitsInFull));
            }
            if let Some(reason) = need_for_full {
                return Ok(CacheChoice::full(reason));
            }
            if !measured.iter().any(|measured| measured.kind == kind) {
                return Ok(CacheChoice::full(PrecisionReason::KindNotMeasured));
            }
            Ok(if fits(CachePrecision::EightBit)? {
                CacheChoice::eight_bit(PrecisionReason::NeededToFit)
            } else {
                CacheChoice::full(PrecisionReason::FitsInNeither)
            })
        }
    }
}

/// Whether some load under `setting` could have eight-bit cells, asked
/// before it is known whether the model fits.
pub fn may_be_eight_bit(
    setting: CachePrecisionSetting,
    kind: ModelKind,
    need_for_full: Option<PrecisionReason>,
) -> bool {
    let only_eight_bit_fits =
        |precision| Ok::<bool, std::convert::Infallible>(precision == CachePrecision::EightBit);
    choose_precision(setting, kind, need_for_full, only_eight_bit_fits)
        .is_ok_and(|choice| choice.precision == CachePrecision::EightBit)
}

#[cfg(test)]
#[path = "precision_tests.rs"]
mod tests;
