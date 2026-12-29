//! Where a model's weights go on a discrete GPU (specs/0126): the whole
//! model on the card when it fits with its context, and otherwise, for a
//! mixture-of-experts model, the expert weights of the first layers in host
//! memory and everything else on the card. Computed from the header and the
//! card's free memory alone, before any runtime code runs (MOE-9).

use super::estimate::with_margin;
use crate::errors::MemoryError;
use anet_gguf::experts::{expert_tensor_layer, EXPERT_TENSOR_NAMES};
use anet_gguf::TensorInfo;
use std::ffi::CString;

/// The runtime always keeps the input layer in host memory
/// (`src/lm-model.cpp`, `dev_input`).
const TOKEN_EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";

/// What a GPU load needs to know about the card it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardFacts {
    pub free_bytes: u64,
    pub shares_host_memory: bool,
}

/// Where the weights of a GPU load go. `host_expert_layers` is 0 when the
/// whole model is on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPlacement {
    /// The expert weights of layers `0..host_expert_layers` stay in host
    /// memory.
    pub host_expert_layers: u32,
    /// The weights the card holds.
    pub card_bytes: u64,
    /// The weights host memory holds: the input layer and the experts of
    /// the first `host_expert_layers` layers.
    pub host_bytes: u64,
}

impl GpuPlacement {
    pub fn splits_experts(&self) -> bool {
        self.host_expert_layers > 0
    }
}

/// The weights of a model sorted by where a split can put them.
struct WeightSides {
    /// Everything but the input layer and the experts, plus the input
    /// layer again when the output is tied to it: the runtime duplicates
    /// it onto the output layer's device.
    always_on_card: u64,
    always_on_host: u64,
    /// Expert bytes per layer, index = layer.
    experts_by_layer: Vec<u64>,
}

fn weight_sides(tensors: &[TensorInfo]) -> Result<WeightSides, MemoryError> {
    let mut sides = WeightSides {
        always_on_card: 0,
        always_on_host: 0,
        experts_by_layer: Vec::new(),
    };
    let add = |total: &mut u64, bytes: u64| -> Result<(), MemoryError> {
        *total = total.checked_add(bytes).ok_or(MemoryError::SizeOverflow)?;
        Ok(())
    };
    let tied_output = !tensors.iter().any(|tensor| tensor.name == OUTPUT);
    for tensor in tensors {
        if tensor.name == TOKEN_EMBEDDING {
            add(&mut sides.always_on_host, tensor.bytes)?;
            if tied_output {
                add(&mut sides.always_on_card, tensor.bytes)?;
            }
            continue;
        }
        match expert_tensor_layer(&tensor.name) {
            Some(layer) => {
                let index = layer as usize;
                if sides.experts_by_layer.len() <= index {
                    sides.experts_by_layer.resize(index + 1, 0);
                }
                add(&mut sides.experts_by_layer[index], tensor.bytes)?;
            }
            None => add(&mut sides.always_on_card, tensor.bytes)?,
        }
    }
    Ok(sides)
}

/// The placement of MOE-7, MOE-8, MOE-10 and MOE-15. `context_bytes` is the
/// reservation of the context the model will be served with, margin
/// included.
pub(crate) fn plan_gpu_placement(
    tensors: &[TensorInfo],
    has_experts: bool,
    file_bytes: u64,
    context_bytes: u64,
    card: CardFacts,
) -> Result<GpuPlacement, MemoryError> {
    let sides = weight_sides(tensors)?;
    let experts_total: u64 = sides.experts_by_layer.iter().sum();
    let whole = GpuPlacement {
        host_expert_layers: 0,
        card_bytes: sides.always_on_card + experts_total,
        host_bytes: sides.always_on_host,
    };
    // A dense model, or any model on a GPU that shares the host's memory,
    // is placed by the rule of specs/0004 (MOE-15, MOE-16).
    if !has_experts || card.shares_host_memory {
        if file_bytes > card.free_bytes {
            return Err(MemoryError::InsufficientGpuMemory {
                required_gb: file_bytes as f64 / 1e9,
                available_gb: card.free_bytes as f64 / 1e9,
            });
        }
        return Ok(whole);
    }
    let card_need = |card_weights: u64| with_margin(card_weights).saturating_add(context_bytes);
    if card_need(whole.card_bytes) <= card.free_bytes {
        return Ok(whole);
    }
    let mut on_card = whole.card_bytes;
    let mut on_host = whole.host_bytes;
    for (layer, layer_experts) in sides.experts_by_layer.iter().enumerate() {
        on_card -= layer_experts;
        on_host += layer_experts;
        if card_need(on_card) <= card.free_bytes {
            return Ok(GpuPlacement {
                host_expert_layers: u32::try_from(layer + 1).map_err(|_| {
                    MemoryError::InvalidArchitecture(format!("{} layers", layer + 1))
                })?,
                card_bytes: on_card,
                host_bytes: on_host,
            });
        }
    }
    Err(MemoryError::CardTooSmallForNonExperts {
        needed_bytes: card_need(sides.always_on_card),
        free_bytes: card.free_bytes,
    })
}

/// The placement with the experts of one layer more in host memory, for a
/// split whose measured figures do not fit the card after all (specs/0191,
/// MSR-14); none where no split is allowed or every expert is there already.
pub(crate) fn next_split(
    tensors: &[TensorInfo],
    has_experts: bool,
    card: CardFacts,
    placement: GpuPlacement,
) -> Result<Option<GpuPlacement>, MemoryError> {
    if !has_experts || card.shares_host_memory {
        return Ok(None);
    }
    let sides = weight_sides(tensors)?;
    let moved = sides
        .experts_by_layer
        .get(placement.host_expert_layers as usize);
    Ok(moved.map(|bytes| GpuPlacement {
        host_expert_layers: placement.host_expert_layers + 1,
        card_bytes: placement.card_bytes.saturating_sub(*bytes),
        host_bytes: placement.host_bytes.saturating_add(*bytes),
    }))
}

/// The runtime's tensor placement pattern for the expert tensors of layers
/// `0..host_expert_layers` (MOE-13): anchored at both ends, so it selects
/// exactly the tensors `expert_tensor_layer` gives one of those layers.
/// None of the names holds a character the pattern language treats
/// specially.
pub(crate) fn host_expert_pattern(host_expert_layers: u32) -> CString {
    let layers: Vec<String> = (0..host_expert_layers)
        .map(|layer| layer.to_string())
        .collect();
    let pattern = format!(
        r"^blk\.(?:{})\.(?:{})\.(?:weight|bias|scale)$",
        layers.join("|"),
        EXPERT_TENSOR_NAMES.join("|")
    );
    CString::new(pattern).expect("layer numbers and tensor names hold no NUL byte")
}

#[cfg(test)]
mod tests;
