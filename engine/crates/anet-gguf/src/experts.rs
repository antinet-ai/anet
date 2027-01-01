//! The mixture-of-experts facts of a header (specs/0126): which tensors
//! are expert weights, and the expert counts checked exactly as the pinned
//! The runtime asserts them (`src/lm-model.cpp`, `load_hparams`), so a file
//! that would abort the process inside the runtime is refused here with a
//! reason instead (MOE-4, MOE-5).

use crate::{GgufError, GgufHeader, TensorInfo};

/// `LM_MAX_EXPERTS` in the pinned the runtime (`src/lm-hparams.h`).
pub const MAX_EXPERTS: u32 = 512;

/// The expert weights (op `ANET_OP_MUL_MAT_ID`, three-dimensional) as the
/// pinned the runtime names them: `blk.<layer>.<name>.weight`, with optional
/// `.bias` and `.scale` tensors of the same name.
pub const EXPERT_TENSOR_NAMES: &[&str] = &[
    "ffn_down_chexps",
    "ffn_down_exps",
    "ffn_gate_chexps",
    "ffn_gate_exps",
    "ffn_gate_up_exps",
    "ffn_up_chexps",
    "ffn_up_exps",
];

/// Architectures whose loader reads one expert or none as a dense model
/// (`LLM_ARCH_HUNYUAN_DENSE`, `LLM_ARCH_HUNYUAN_VL`).
const DENSE_WHEN_ONE_EXPERT: &[&str] = &["hunyuan-dense", "hunyuan_vl"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayout {
    /// `<arch>.expert_count`.
    pub count: u32,
    /// `<arch>.expert_used_count`: experts each token goes through, in the
    /// layer with the most where the header lists them layer by layer
    /// (specs/0192, FAM-12).
    pub used: u32,
    /// `<arch>.expert_group_count`.
    pub groups: u32,
    /// `<arch>.expert_group_used_count`.
    pub groups_used: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    #[error("The model header has no general.architecture")]
    MissingArchitecture,
    #[error(transparent)]
    Header(#[from] GgufError),
    #[error("{field} is {value}; the runtime allows at most {limit}")]
    TooMany {
        field: &'static str,
        value: u32,
        limit: u32,
    },
    #[error("{field} is {value}, but it must be {relation} {other_field} ({other_value})")]
    Inconsistent {
        field: &'static str,
        value: u32,
        relation: &'static str,
        other_field: &'static str,
        other_value: u32,
    },
    #[error("The header declares {count} experts but holds no expert weight")]
    NoExpertWeights { count: u32 },
    #[error(
        "Expert weight {name:?} has dimensions {dims:?}; it must be three-dimensional with {expected} experts in its last dimension"
    )]
    BadExpertWeight {
        name: String,
        dims: Vec<u64>,
        expected: String,
    },
    #[error("The header declares no experts but holds expert weight {name:?}")]
    UndeclaredExpertWeight { name: String },
}

/// The layer of a tensor that belongs to an expert weight
/// (`blk.<layer>.<expert name>.<weight, bias or scale>`), or `None` for any
/// other tensor.
pub fn expert_tensor_layer(tensor_name: &str) -> Option<u32> {
    let rest = tensor_name.strip_prefix("blk.")?;
    let (layer, rest) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (name, suffix) = rest.split_once('.')?;
    if !EXPERT_TENSOR_NAMES.contains(&name) || !matches!(suffix, "weight" | "bias" | "scale") {
        return None;
    }
    layer.parse().ok()
}

/// Whether a tensor is an expert weight matrix, the one the runtime
/// multiplies with `MUL_MAT_ID` and the CPU may repack.
pub fn is_expert_weight(tensor_name: &str) -> bool {
    expert_tensor_layer(tensor_name).is_some() && tensor_name.ends_with(".weight")
}

/// The checked expert layout of a header: `None` for a dense model.
pub fn expert_layout(header: &GgufHeader) -> Result<Option<ExpertLayout>, ExpertError> {
    let architecture = header
        .string("general.architecture")?
        .ok_or(ExpertError::MissingArchitecture)?;
    let key = |name: &str| -> Result<u32, GgufError> {
        Ok(header.u32(&format!("{architecture}.{name}"))?.unwrap_or(0))
    };
    let mut layout = ExpertLayout {
        count: key("expert_count")?,
        used: header
            .u32_or_largest(&format!("{architecture}.expert_used_count"))?
            .unwrap_or(0),
        groups: key("expert_group_count")?,
        groups_used: key("expert_group_used_count")?,
    };
    if DENSE_WHEN_ONE_EXPERT.contains(&architecture) && layout.count <= 1 {
        layout.count = 0;
        layout.used = 0;
    }
    check_counts(&layout)?;
    if layout.count == 0 {
        if let Some(tensor) = header
            .tensors
            .iter()
            .find(|tensor| is_expert_weight(&tensor.name))
        {
            return Err(ExpertError::UndeclaredExpertWeight {
                name: tensor.name.clone(),
            });
        }
        return Ok(None);
    }
    check_expert_weights(&header.tensors, layout.count)?;
    Ok(Some(layout))
}

/// The asserts of `load_hparams`, in its order.
fn check_counts(layout: &ExpertLayout) -> Result<(), ExpertError> {
    if layout.count > MAX_EXPERTS {
        return Err(ExpertError::TooMany {
            field: "expert_count",
            value: layout.count,
            limit: MAX_EXPERTS,
        });
    }
    let inconsistent = |field, value, relation, other_field, other_value| {
        Err(ExpertError::Inconsistent {
            field,
            value,
            relation,
            other_field,
            other_value,
        })
    };
    if layout.used > layout.count {
        return inconsistent(
            "expert_used_count",
            layout.used,
            "at most",
            "expert_count",
            layout.count,
        );
    }
    if layout.count == 0 {
        if layout.groups != 0 {
            return inconsistent(
                "expert_group_count",
                layout.groups,
                "0 without experts, like",
                "expert_count",
                layout.count,
            );
        }
        return Ok(());
    }
    if layout.used == 0 {
        return inconsistent(
            "expert_used_count",
            layout.used,
            "at least 1 with",
            "expert_count",
            layout.count,
        );
    }
    if layout.groups >= layout.count {
        return inconsistent(
            "expert_group_count",
            layout.groups,
            "below",
            "expert_count",
            layout.count,
        );
    }
    if layout.groups > 1 {
        if !layout.count.is_multiple_of(layout.groups) {
            return inconsistent(
                "expert_group_count",
                layout.groups,
                "a divisor of",
                "expert_count",
                layout.count,
            );
        }
        if layout.groups_used == 0 || layout.groups_used >= layout.groups {
            return inconsistent(
                "expert_group_used_count",
                layout.groups_used,
                "at least 1 and below",
                "expert_group_count",
                layout.groups,
            );
        }
    }
    Ok(())
}

/// Every expert weight is `[rows, columns, experts]`: the full expert count
/// for `*_exps`, a share of it for the chunked `*_chexps` (MOE-5).
fn check_expert_weights(tensors: &[TensorInfo], count: u32) -> Result<(), ExpertError> {
    let mut found = false;
    for tensor in tensors
        .iter()
        .filter(|tensor| is_expert_weight(&tensor.name))
    {
        found = true;
        let experts = tensor.ne(2);
        let chunked = tensor.name.contains("_chexps.");
        // A dimension of one at the end is none, to the runtime as here.
        let fits = tensor.rank() <= 3
            && if chunked {
                experts >= 1 && experts <= u64::from(count)
            } else {
                experts == u64::from(count)
            };
        if !fits {
            return Err(ExpertError::BadExpertWeight {
                name: tensor.name.clone(),
                dims: tensor.dims.clone(),
                expected: if chunked {
                    format!("at most {count}")
                } else {
                    count.to_string()
                },
            });
        }
    }
    if !found {
        return Err(ExpertError::NoExpertWeights { count });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
