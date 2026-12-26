//! What the memory estimate needs to know about a model, read from its
//! GGUF header with the rules the runtime's own loader applies
//! (`src/lm-model.cpp` and `src/models/*.cpp` in the pinned copy):
//! per-layer head counts, head sizes, which layers attend over a sliding
//! window, which have no key-value cache, which are recurrent, and the
//! recurrent state sizes (specs/0022, MEM-4).

use std::num::NonZeroU32;

use crate::errors::MemoryError;
use crate::infill::holds_infill_marks;
use anet_gguf::GgufHeader;

/// Architectures whose `create_memory` returns no memory at all: encoders
/// and diffusion models, which hold no cache between tokens.
const NO_MEMORY: &[&str] = &[
    "bert",
    "jina-bert-v2",
    "jina-bert-v3",
    "nomic-bert",
    "nomic-bert-moe",
    "neo-bert",
    "eurobert",
    "wavtokenizer-dec",
    "modern-bert",
    "gemma-embedding",
    "dream",
    "llada",
    "llada-moe",
    "rnd1",
];

/// Architectures whose every layer is recurrent (`llm_arch_is_recurrent`).
const RECURRENT: &[&str] = &["mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"];

/// Hybrids whose recurrent layers are short convolutions.
const SHORT_CONVOLUTION: &[&str] = &["lfm2", "lfm2moe", "lfm3"];

/// Hybrids whose recurrent layers are the ones without key-value heads.
const RECURRENT_WHERE_NO_KV_HEADS: &[&str] = &[
    "jamba",
    "plamo2",
    "granitehybrid",
    "lfm2",
    "lfm2moe",
    "lfm3",
];

/// Architectures whose cache rules the estimator does not transcribe: the
/// spec covers what the floor runs, and a model of one of these is
/// refused with its name rather than estimated wrongly.
const UNSUPPORTED: &[&str] = &["deepseek4", "kimi-linear", "nanbeige", "qwen3next"];

/// It works beside a model and is no model to load alone.
pub(crate) const BLOCK_DRAFTER: &str = "dflash";

const EXAONE4_LAYERS_WITH_WINDOW: u32 = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelShape {
    pub architecture: String,
    /// The longest context the model was trained for (`n_ctx_train`).
    pub context_length: u32,
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    /// Per layer (`n_head_arr`).
    pub n_head: Vec<u32>,
    /// Per layer (`n_head_kv_arr`).
    pub n_head_kv: Vec<u32>,
    /// Per layer (`n_ff_arr`).
    pub n_ff: Vec<u32>,
    pub head_k_full: u32,
    pub head_v_full: u32,
    pub head_k_swa: u32,
    pub head_v_swa: u32,
    pub n_swa: u32,
    /// Per layer (`is_swa_impl`).
    pub swa_layers: Vec<bool>,
    /// `n_layer_kv_from_start`: layers from this index on have no cache.
    pub kv_layers_from_start: Option<u32>,
    pub mla: bool,
    /// Per layer (`n_embd_k_idx`): the 32-bit values beside each cell by
    /// which sparse attention finds its blocks.
    pub key_index: Vec<u32>,
    /// Per layer (`is_recr_impl`).
    pub recurrent_layers: Vec<bool>,
    /// `n_embd_r` and `n_embd_s`, zero when no layer is recurrent.
    pub n_embd_r: u64,
    pub n_embd_s: u64,
    /// Whether the model holds any cache at all; false for encoders.
    pub has_memory: bool,
    /// Falcon-H1 attends and recurs in every layer.
    pub kv_on_recurrent_layers: bool,
    /// Whether the vocabulary holds the marks of an infill format, so its
    /// contexts have a sequence for completions (specs/0172, FIM-30).
    pub holds_infill_marks: bool,
}

fn architecture_of(header: &GgufHeader) -> Result<String, MemoryError> {
    Ok(header
        .string("general.architecture")?
        .ok_or_else(|| MemoryError::MissingMetadata("general.architecture".to_string()))?
        .to_string())
}

/// `lm_hparams::set_swa_pattern`.
fn swa_pattern(n_layer: u32, period: u32, dense_first: bool) -> Vec<bool> {
    (0..n_layer)
        .map(|layer| {
            if dense_first {
                period == 0 || !layer.is_multiple_of(period)
            } else {
                period == 0 || layer % period < period - 1
            }
        })
        .collect()
}

enum WindowPattern {
    Period { default: u32, dense_first: bool },
    PeriodOrLayers { default: u32, dense_first: bool },
    Layers,
}

impl ModelShape {
    /// Whether a cut back of this model's recurrent state through the
    /// runtime's snapshots restores it exactly: measured for the short
    /// convolutions (specs/0146, BDS-1); the gated delta-net snapshots of
    /// the runtime copy differ from a sequence that never read the cut
    /// tokens, so those models draft nothing.
    pub fn recurrent_rollback_is_exact(&self) -> bool {
        SHORT_CONVOLUTION.contains(&self.architecture.as_str())
    }

    /// Whether tokens it read can be cut out again. A model with recurrent
    /// layers needs the state it had before them for that.
    pub(crate) fn takes_drafts_back(&self) -> bool {
        self.recurrent_rollback_is_exact()
            || !self.recurrent_layers.iter().any(|recurrent| *recurrent)
    }

    pub fn from_header(header: &GgufHeader) -> Result<ModelShape, MemoryError> {
        let architecture = architecture_of(header)?;
        if UNSUPPORTED.contains(&architecture.as_str()) || architecture == BLOCK_DRAFTER {
            return Err(MemoryError::UnsupportedArchitecture(architecture));
        }
        Self::read(header, architecture)
    }

    /// The shape of a block drafter, which keeps a plain cache and answers
    /// nobody alone (specs/0174, DRM-23).
    pub(crate) fn of_block_drafter(header: &GgufHeader) -> Result<ModelShape, MemoryError> {
        let architecture = architecture_of(header)?;
        if architecture != BLOCK_DRAFTER {
            return Err(MemoryError::UnsupportedArchitecture(architecture));
        }
        Self::read(header, architecture)
    }

    fn read(header: &GgufHeader, architecture: String) -> Result<ModelShape, MemoryError> {
        let keys = Keys {
            header,
            architecture: &architecture,
        };
        let context_length = keys.required_u32("context_length")?;
        let n_layer = keys.required_u32("block_count")?;
        let n_embd = keys.required_u32("embedding_length")?;
        let n_vocab = match header.array_len("tokenizer.ggml.tokens")? {
            Some(tokens) => u32::try_from(tokens).map_err(|_| {
                MemoryError::InvalidArchitecture(format!("{tokens} tokens do not fit a u32"))
            })?,
            None => keys.required_u32("vocab_size")?,
        };
        let n_head = keys.per_layer("attention.head_count", n_layer, 0)?;
        let n_head_kv = match header.u32_per_layer(&keys.key("attention.head_count_kv"), n_layer)? {
            Some(values) => values,
            None => n_head.clone(),
        };
        let n_ff = keys.per_layer("feed_forward_length", n_layer, 0)?;

        let (head_k_full, head_v_full) = match n_head.first().copied().unwrap_or(0) {
            0 => (0, 0),
            first_layer_heads => (
                keys.u32_or("attention.key_length", n_embd / first_layer_heads)?,
                keys.u32_or("attention.value_length", n_embd / first_layer_heads)?,
            ),
        };
        let head_k_swa = keys.u32_or("attention.key_length_swa", head_k_full)?;
        let head_v_swa = keys.u32_or("attention.value_length_swa", head_v_full)?;

        let mla = architecture == "deepseek2"
            && keys.u32_or("attention.key_length_mla", 0)? != 0
            && keys.u32_or("attention.value_length_mla", 0)? != 0;

        let key_index = if architecture == "minimax-m3" {
            let first_indexed = keys.u32_or("leading_dense_block_count", 0)?;
            let values = keys.required_u32("attention.indexer.key_length")?;
            (0..n_layer)
                .map(|layer| if layer < first_indexed { 0 } else { values })
                .collect()
        } else {
            vec![0; n_layer as usize]
        };

        let has_memory = !NO_MEMORY.contains(&architecture.as_str());
        let qwen35_layers = match architecture.as_str() {
            "qwen35" | "qwen35moe" => Some(keys.qwen35_layers(n_layer)?),
            _ => None,
        };
        let kv_layers_from_start = match architecture.as_str() {
            "gemma3n" => Some(20),
            "gemma4" | "gemma4-assistant" => {
                let shared = keys.u32_or("attention.shared_kv_layers", 0)?;
                Some(n_layer.saturating_sub(shared))
            }
            _ => qwen35_layers.as_ref().map(|(trunk, _)| *trunk),
        };

        let recurrent_layers: Vec<bool> = match architecture.as_str() {
            _ if qwen35_layers.is_some() => qwen35_layers
                .map(|(_, recurrent)| recurrent)
                .unwrap_or_default(),
            name if RECURRENT.contains(&name) => vec![true; n_layer as usize],
            "falcon-h1" => vec![true; n_layer as usize],
            name if RECURRENT_WHERE_NO_KV_HEADS.contains(&name) => {
                n_head_kv.iter().map(|heads| *heads == 0).collect()
            }
            "nemotron_h" | "nemotron_h_moe" => n_head_kv
                .iter()
                .zip(&n_ff)
                .map(|(heads, ff)| *heads == 0 && *ff == 0)
                .collect(),
            _ => vec![false; n_layer as usize],
        };
        let (n_embd_r, n_embd_s) = if recurrent_layers.iter().any(|recurrent| *recurrent) {
            keys.recurrent_state(n_embd)?
        } else {
            (0, 0)
        };

        let (n_swa, swa_layers) = keys.sliding_window(n_layer, &recurrent_layers)?;
        let kv_on_recurrent_layers = keys.architecture == "falcon-h1";

        Ok(ModelShape {
            architecture,
            context_length,
            n_layer,
            n_embd,
            n_vocab,
            n_head,
            n_head_kv,
            n_ff,
            head_k_full,
            head_v_full,
            head_k_swa,
            head_v_swa,
            n_swa,
            swa_layers,
            kv_layers_from_start,
            mla,
            key_index,
            recurrent_layers,
            n_embd_r,
            n_embd_s,
            has_memory,
            kv_on_recurrent_layers,
            holds_infill_marks: holds_infill_marks(header),
        })
    }

    /// The sequences of a chat context in which `ordinary` requests may be
    /// computed at once: one more where completions have their own.
    pub fn context_sequences(&self, ordinary: NonZeroU32) -> NonZeroU32 {
        if self.holds_infill_marks {
            ordinary.saturating_add(1)
        } else {
            ordinary
        }
    }

    pub fn is_swa(&self, layer: u32) -> bool {
        self.swa_layers[layer as usize]
    }

    pub fn has_window_layers(&self) -> bool {
        self.swa_layers.contains(&true)
    }

    /// The window of the layers that keep only its cells, and 0 where no
    /// layer does.
    pub fn window_tokens(&self) -> u32 {
        let holds_a_window =
            (0..self.n_layer).any(|layer| self.is_swa(layer) && self.kv_layer(layer));
        if holds_a_window {
            self.n_swa
        } else {
            0
        }
    }

    pub fn is_recurrent(&self, layer: u32) -> bool {
        self.recurrent_layers[layer as usize]
    }

    pub fn has_recurrent_layers(&self) -> bool {
        self.recurrent_layers.contains(&true)
    }

    /// `lm_hparams::has_kv`.
    pub fn has_kv(&self, layer: u32) -> bool {
        self.kv_layers_from_start
            .is_none_or(|from_start| layer < from_start)
    }

    /// Whether the layer holds a key-value cache: the layer filter of the
    /// plain, sliding-window and hybrid caches.
    pub fn kv_layer(&self, layer: u32) -> bool {
        self.has_memory
            && self.has_kv(layer)
            && (self.kv_on_recurrent_layers || !self.is_recurrent(layer))
    }

    pub fn head_k(&self, layer: u32) -> u32 {
        if self.is_swa(layer) {
            self.head_k_swa
        } else {
            self.head_k_full
        }
    }

    pub fn head_v(&self, layer: u32) -> u32 {
        if self.is_swa(layer) {
            self.head_v_swa
        } else {
            self.head_v_full
        }
    }

    pub fn n_head_max(&self) -> u32 {
        self.n_head.iter().copied().max().unwrap_or(0)
    }
}

struct Keys<'a> {
    header: &'a GgufHeader,
    architecture: &'a str,
}

impl Keys<'_> {
    fn key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.architecture)
    }

    fn required_u32(&self, suffix: &str) -> Result<u32, MemoryError> {
        let key = self.key(suffix);
        self.header
            .u32(&key)?
            .ok_or(MemoryError::MissingMetadata(key))
    }

    fn u32_or(&self, suffix: &str, default: u32) -> Result<u32, MemoryError> {
        Ok(self.header.u32(&self.key(suffix))?.unwrap_or(default))
    }

    fn per_layer(&self, suffix: &str, n_layer: u32, default: u32) -> Result<Vec<u32>, MemoryError> {
        Ok(self
            .header
            .u32_per_layer(&self.key(suffix), n_layer)?
            .unwrap_or_else(|| vec![default; n_layer as usize]))
    }

    /// The layers before the multi-token-prediction ones. The runtime
    /// aborts on a model that has no other.
    fn trunk_layers(&self, n_layer: u32) -> Result<u32, MemoryError> {
        let prediction_layers = self.u32_or("nextn_predict_layers", 0)?;
        if prediction_layers >= n_layer {
            return Err(MemoryError::InvalidArchitecture(format!(
                "{} declares {prediction_layers} prediction layers in a model of {n_layer} layers; they must be fewer",
                self.architecture
            )));
        }
        Ok(n_layer - prediction_layers)
    }

    /// Qwen3.5's trunk and its recurrent layers (`src/models/qwen35.cpp`
    /// and `qwen35moe.cpp`, `load_arch_hparams`; the hybrid filters of
    /// `create_memory`): the multi-token-prediction layers after the trunk
    /// hold no cache in a chat context, and the linear-attention layers of
    /// the trunk hold a recurrent state instead of a key-value cache. The
    /// two values the runtime would abort on, or divide by, are refused.
    fn qwen35_layers(&self, n_layer: u32) -> Result<(u32, Vec<bool>), MemoryError> {
        let trunk = self.trunk_layers(n_layer)?;
        let marked = match self
            .header
            .bool_per_layer(&self.key("attention.recurrent_layers"), n_layer)?
        {
            Some(marked) => marked,
            None => {
                let interval = self.u32_or("full_attention_interval", 4)?;
                if interval == 0 {
                    return Err(MemoryError::InvalidArchitecture(format!(
                        "{} declares a full attention interval of 0",
                        self.architecture
                    )));
                }
                (0..n_layer)
                    .map(|layer| (layer + 1) % interval != 0)
                    .collect()
            }
        };
        let recurrent = marked
            .into_iter()
            .zip(0..n_layer)
            .map(|(marked, layer)| marked && layer < trunk)
            .collect();
        Ok((trunk, recurrent))
    }

    /// `n_embd_r` and `n_embd_s` from the recurrent keys (`lm-hparams.cpp`).
    fn recurrent_state(&self, n_embd: u32) -> Result<(u64, u64), MemoryError> {
        let n_embd = u64::from(n_embd);
        let wkv_head_size = u64::from(self.u32_or("wkv.head_size", 0)?);
        let token_shift_count = u64::from(self.u32_or("token_shift_count", 2)?);
        // The runtime requires the convolution length of these models and
        // reports a missing one only in its log, so it is named here first.
        let shortconv_cache = if SHORT_CONVOLUTION.contains(&self.architecture) {
            u64::from(self.required_u32("shortconv.l_cache")?)
        } else {
            u64::from(self.u32_or("shortconv.l_cache", 0)?)
        };
        let ssm_d_conv = u64::from(self.u32_or("ssm.conv_kernel", 0)?);
        let ssm_d_inner = u64::from(self.u32_or("ssm.inner_size", 0)?);
        let ssm_d_state = u64::from(self.u32_or("ssm.state_size", 0)?);
        let ssm_n_group = u64::from(self.u32_or("ssm.group_count", 0)?);
        let n_embd_r = if wkv_head_size != 0 {
            token_shift_count * n_embd
        } else if shortconv_cache != 0 {
            n_embd * (shortconv_cache - 1)
        } else {
            ssm_d_conv.saturating_sub(1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
        };
        let n_embd_s = if wkv_head_size != 0 {
            n_embd * wkv_head_size
        } else {
            ssm_d_state * ssm_d_inner
        };
        Ok((n_embd_r, n_embd_s))
    }

    /// The window size and the per-layer pattern, architecture by
    /// architecture as `src/models/*.cpp` sets them.
    fn sliding_window(
        &self,
        n_layer: u32,
        recurrent_layers: &[bool],
    ) -> Result<(u32, Vec<bool>), MemoryError> {
        let none = (0, vec![false; n_layer as usize]);
        let window_key = self.key("attention.sliding_window");
        let window = self.header.u32(&window_key)?;
        let required_window = || window.ok_or(MemoryError::MissingMetadata(window_key.clone()));
        let (n_swa, pattern) = match self.architecture {
            "gemma2" => (
                window.unwrap_or(4096),
                WindowPattern::Period {
                    default: 2,
                    dense_first: false,
                },
            ),
            "gemma3" => match window {
                Some(n_swa) if n_swa > 0 => (
                    n_swa,
                    WindowPattern::Period {
                        default: 6,
                        dense_first: false,
                    },
                ),
                _ => return Ok(none),
            },
            "gemma3n" => (
                required_window()?,
                WindowPattern::Period {
                    default: 5,
                    dense_first: false,
                },
            ),
            "gemma4" | "gemma4-assistant" => (required_window()?, WindowPattern::Layers),
            "llama4" => match window {
                Some(0) => return Ok(none),
                _ => (
                    8192,
                    WindowPattern::Period {
                        default: 4,
                        dense_first: false,
                    },
                ),
            },
            "cohere2" => (
                required_window()?,
                WindowPattern::Period {
                    default: 4,
                    dense_first: false,
                },
            ),
            "cohere2moe" => (
                required_window()?,
                WindowPattern::PeriodOrLayers {
                    default: 4,
                    dense_first: true,
                },
            ),
            "gpt-oss" => (
                required_window()?,
                WindowPattern::Period {
                    default: 2,
                    dense_first: false,
                },
            ),
            // The runtime gives only the 32B model of this architecture a
            // window, whatever window the smaller ones name.
            "exaone4" if n_layer != EXAONE4_LAYERS_WITH_WINDOW => return Ok(none),
            "exaone4" => (
                window.unwrap_or(4096),
                WindowPattern::Period {
                    default: 4,
                    dense_first: false,
                },
            ),
            "exaone-moe" => (
                required_window()?,
                WindowPattern::Period {
                    default: 4,
                    dense_first: false,
                },
            ),
            "olmo2" | "afmoe" => match window {
                Some(n_swa) if n_swa > 0 => (
                    n_swa,
                    WindowPattern::Period {
                        default: 4,
                        dense_first: false,
                    },
                ),
                _ => return Ok(none),
            },
            "smallthinker" => match window {
                Some(n_swa) if n_swa > 0 => (
                    4096,
                    WindowPattern::Period {
                        default: 4,
                        dense_first: true,
                    },
                ),
                _ => return Ok(none),
            },
            "laguna" => match window {
                Some(n_swa) if n_swa > 0 => (
                    n_swa,
                    WindowPattern::Period {
                        default: 4,
                        dense_first: true,
                    },
                ),
                _ => return Ok(none),
            },
            "mellum" => match window {
                Some(n_swa) if n_swa > 0 => (
                    n_swa,
                    WindowPattern::PeriodOrLayers {
                        default: 4,
                        dense_first: false,
                    },
                ),
                _ => return Ok(none),
            },
            "plamo3" => match window {
                Some(n_swa) if n_swa > 0 => (
                    n_swa,
                    WindowPattern::Period {
                        default: 8,
                        dense_first: false,
                    },
                ),
                _ => return Ok(none),
            },
            "lfm3" | "mimo2" | "step35" => (required_window()?, WindowPattern::Layers),
            "lfm2" => match window {
                Some(n_swa) if n_swa > 0 => {
                    let layers = recurrent_layers
                        .iter()
                        .map(|recurrent| !recurrent)
                        .collect();
                    return Ok((n_swa, layers));
                }
                _ => return Ok(none),
            },
            _ => return Ok(none),
        };
        let pattern_key = self.key("attention.sliding_window_pattern");
        // The runtime knows the prediction layers of this architecture
        // before it reads the pattern, and gives them no window.
        let layers_with_pattern = if self.architecture == "cohere2moe" {
            self.trunk_layers(n_layer)?
        } else {
            n_layer
        };
        let mut layers = match pattern {
            WindowPattern::Period {
                default,
                dense_first,
            } => {
                let period = self.header.u32(&pattern_key)?.unwrap_or(default);
                swa_pattern(layers_with_pattern, period, dense_first)
            }
            WindowPattern::PeriodOrLayers {
                default,
                dense_first,
            } => match self.header.get(&pattern_key) {
                None => swa_pattern(layers_with_pattern, default, dense_first),
                Some(anet_gguf::MetadataValue::U32(period)) => {
                    swa_pattern(layers_with_pattern, *period, dense_first)
                }
                Some(_) => self
                    .header
                    .bool_per_layer(&pattern_key, layers_with_pattern)?
                    .ok_or(MemoryError::MissingMetadata(pattern_key))?,
            },
            WindowPattern::Layers => self
                .header
                .bool_per_layer(&pattern_key, layers_with_pattern)?
                .ok_or(MemoryError::MissingMetadata(pattern_key))?,
        };
        layers.resize(n_layer as usize, false);
        Ok((n_swa, layers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_pattern_matches_the_runtime() {
        assert_eq!(
            swa_pattern(6, 6, false),
            vec![true, true, true, true, true, false]
        );
        assert_eq!(swa_pattern(4, 4, true), vec![false, true, true, true]);
        assert_eq!(swa_pattern(3, 0, false), vec![true, true, true]);
        assert_eq!(swa_pattern(3, 1, false), vec![false, false, false]);
    }

    fn header_of(
        architecture: &str,
        layers: u32,
        extra: &[(&str, anet_gguf::MetadataValue)],
    ) -> GgufHeader {
        use anet_gguf::MetadataValue::{String as Text, U32};
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            Text(architecture.to_string()),
        );
        for (key, value) in [
            ("context_length", 4096),
            ("block_count", layers),
            ("embedding_length", 64),
            ("vocab_size", 100),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
        ] {
            metadata.insert(format!("{architecture}.{key}"), U32(value));
        }
        for (key, value) in extra {
            metadata.insert(format!("{architecture}.{key}"), value.clone());
        }
        GgufHeader {
            version: 3,
            alignment: 32,
            metadata,
            tensors: Vec::new(),
            data_offset: 0,
            data_size: 0,
        }
    }

    /// The runtime reads the pattern as booleans or as numbers.
    #[test]
    fn a_pattern_of_numbers_names_the_window_layers_too() {
        use anet_gguf::{MetadataArray, MetadataValue};
        for architecture in ["mimo2", "step35"] {
            for pattern in [
                MetadataArray::Bool(vec![false, true, true]),
                MetadataArray::I32(vec![0, 1, 1]),
                MetadataArray::U32(vec![0, 1, 1]),
            ] {
                let header = header_of(
                    architecture,
                    3,
                    &[
                        ("attention.sliding_window", MetadataValue::U32(128)),
                        (
                            "attention.sliding_window_pattern",
                            MetadataValue::Array(pattern),
                        ),
                    ],
                );
                let shape = ModelShape::from_header(&header).unwrap();
                assert_eq!(shape.swa_layers, [false, true, true], "{architecture}");
                assert_eq!(shape.window_tokens(), 128, "{architecture}");
            }
        }
    }

    /// `cohere2moe.cpp` counts the prediction layers out first.
    #[test]
    fn a_prediction_layer_of_cohere2moe_has_no_window() {
        use anet_gguf::MetadataValue::U32;
        let header = header_of(
            "cohere2moe",
            6,
            &[
                ("attention.sliding_window", U32(128)),
                ("nextn_predict_layers", U32(1)),
            ],
        );
        let shape = ModelShape::from_header(&header).unwrap();
        assert_eq!(shape.swa_layers, [false, true, true, true, false, false]);
    }

    /// `lm_hparams::n_embd_k_idx`.
    #[test]
    fn the_index_of_sparse_attention_is_counted_after_the_dense_layers() {
        use super::super::estimate::context_memory;
        use super::super::layout::ContextLayout;
        use anet_gguf::MetadataValue::U32;
        let header = header_of(
            "minimax-m3",
            4,
            &[
                ("leading_dense_block_count", U32(1)),
                ("attention.indexer.key_length", U32(128)),
            ],
        );
        let shape = ModelShape::from_header(&header).unwrap();
        assert_eq!(shape.key_index, [0, 128, 128, 128]);
        let layout = ContextLayout::chat(
            1024,
            std::num::NonZeroU32::MIN,
            crate::llm::FlashAttention::On,
        );
        let mut without = shape.clone();
        without.key_index = vec![0; 4];
        let bytes = |shape| context_memory(shape, &layout).unwrap().kv;
        assert_eq!(bytes(&shape) - bytes(&without), 3 * 128 * 4 * 1024);
    }

    fn qwen35_header(extra: &[(&str, anet_gguf::MetadataValue)]) -> GgufHeader {
        use anet_gguf::MetadataValue::U32;
        let mut header = header_of(
            "qwen35moe",
            9,
            &[
                ("ssm.conv_kernel", U32(4)),
                ("ssm.inner_size", U32(32)),
                ("ssm.state_size", U32(8)),
                ("ssm.group_count", U32(2)),
            ],
        );
        for (key, value) in extra {
            header.metadata.insert(key.to_string(), value.clone());
        }
        header
    }

    #[test]
    fn qwen35_attends_every_fourth_trunk_layer_and_recurs_in_the_others() {
        let header = qwen35_header(&[(
            "qwen35moe.nextn_predict_layers",
            anet_gguf::MetadataValue::U32(1),
        )]);
        let shape = ModelShape::from_header(&header).expect("a qwen35 shape");
        let recurrent: Vec<bool> = (0..9).map(|layer| shape.is_recurrent(layer)).collect();
        assert_eq!(
            recurrent,
            vec![true, true, true, false, true, true, true, false, false]
        );
        let cached: Vec<bool> = (0..9).map(|layer| shape.kv_layer(layer)).collect();
        assert_eq!(
            cached,
            vec![false, false, false, true, false, false, false, true, false]
        );
        assert_eq!(shape.n_embd_r, 3 * (32 + 2 * 2 * 8));
        assert_eq!(shape.n_embd_s, 8 * 32);
    }

    #[test]
    fn qwen35_values_the_runtime_aborts_on_are_refused() {
        use anet_gguf::MetadataValue::U32;
        let all_prediction = qwen35_header(&[("qwen35moe.nextn_predict_layers", U32(9))]);
        assert!(matches!(
            ModelShape::from_header(&all_prediction),
            Err(MemoryError::InvalidArchitecture(_))
        ));
        let no_interval = qwen35_header(&[("qwen35moe.full_attention_interval", U32(0))]);
        assert!(matches!(
            ModelShape::from_header(&no_interval),
            Err(MemoryError::InvalidArchitecture(_))
        ));
    }

    #[test]
    fn lfm3_recurs_without_kv_heads_and_windows_the_layers_its_pattern_names() {
        use anet_gguf::MetadataArray;
        use anet_gguf::MetadataValue::{Array, String as Text, U32};
        let kv_heads = [0, 0, 4, 0, 4, 0, 4, 0];
        let windowed = [false, false, false, false, true, false, false, false];
        let mut metadata = std::collections::BTreeMap::new();
        for (key, value) in [
            ("general.architecture", Text("lfm3".to_string())),
            ("lfm3.context_length", U32(4096)),
            ("lfm3.block_count", U32(8)),
            ("lfm3.embedding_length", U32(64)),
            ("lfm3.vocab_size", U32(100)),
            ("lfm3.feed_forward_length", U32(128)),
            ("lfm3.attention.head_count", U32(4)),
            (
                "lfm3.attention.head_count_kv",
                Array(MetadataArray::U32(kv_heads.to_vec())),
            ),
            ("lfm3.attention.key_length", U32(16)),
            ("lfm3.attention.value_length", U32(16)),
            ("lfm3.attention.sliding_window", U32(256)),
            (
                "lfm3.attention.sliding_window_pattern",
                Array(MetadataArray::Bool(windowed.to_vec())),
            ),
            ("lfm3.shortconv.l_cache", U32(7)),
        ] {
            metadata.insert(key.to_string(), value);
        }
        let header = GgufHeader {
            version: 3,
            alignment: 32,
            metadata,
            tensors: Vec::new(),
            data_offset: 0,
            data_size: 0,
        };
        let shape = ModelShape::from_header(&header).expect("an lfm3 shape");
        let recurrent: Vec<bool> = (0..8).map(|layer| shape.is_recurrent(layer)).collect();
        assert_eq!(
            recurrent,
            vec![true, true, false, true, false, true, false, true]
        );
        assert_eq!(shape.swa_layers, windowed.to_vec());
        assert_eq!(shape.n_swa, 256);
        assert_eq!(shape.n_embd_r, 64 * 6);
    }
}
