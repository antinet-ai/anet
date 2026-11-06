//! What the memory estimate needs to know about a model, read from its
//! GGUF header with the rules llama.cpp's own loader applies
//! (`src/llama-model.cpp` and `src/models/*.cpp` in the pinned copy):
//! per-layer head counts, head sizes, which layers attend over a sliding
//! window, which have no key-value cache, which are recurrent, and the
//! recurrent state sizes (specs/0022, MEM-4).

use crate::errors::MemoryError;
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

/// Hybrids whose recurrent layers are the ones without key-value heads.
const RECURRENT_WHERE_NO_KV_HEADS: &[&str] =
    &["jamba", "plamo2", "granitehybrid", "lfm2", "lfm2moe"];

/// Architectures whose cache rules the estimator does not transcribe: the
/// spec covers what the floor runs, and a model of one of these is
/// refused with its name rather than estimated wrongly.
const UNSUPPORTED: &[&str] = &[
    "deepseek4",
    "dflash",
    "kimi-linear",
    "nanbeige",
    "qwen35",
    "qwen35moe",
    "qwen3next",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelShape {
    pub architecture: String,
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
    /// Per layer (`is_recr_impl`).
    pub recurrent_layers: Vec<bool>,
    /// `n_embd_r` and `n_embd_s`, zero when no layer is recurrent.
    pub n_embd_r: u64,
    pub n_embd_s: u64,
    /// Whether the model holds any cache at all; false for encoders.
    pub has_memory: bool,
    /// Falcon-H1 attends and recurs in every layer.
    pub kv_on_recurrent_layers: bool,
}

/// `llama_hparams::set_swa_pattern`.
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
    pub fn from_header(header: &GgufHeader) -> Result<ModelShape, MemoryError> {
        let architecture = header
            .string("general.architecture")?
            .ok_or_else(|| MemoryError::MissingMetadata("general.architecture".to_string()))?
            .to_string();
        if UNSUPPORTED.contains(&architecture.as_str()) {
            return Err(MemoryError::UnsupportedArchitecture(architecture));
        }
        let keys = Keys {
            header,
            architecture: &architecture,
        };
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

        let has_memory = !NO_MEMORY.contains(&architecture.as_str());
        let kv_layers_from_start = match architecture.as_str() {
            "gemma3n" => Some(20),
            "gemma4" | "gemma4-assistant" => {
                let shared = keys.u32_or("attention.shared_kv_layers", 0)?;
                Some(n_layer.saturating_sub(shared))
            }
            _ => None,
        };

        let recurrent_layers: Vec<bool> = match architecture.as_str() {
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
            recurrent_layers,
            n_embd_r,
            n_embd_s,
            has_memory,
            kv_on_recurrent_layers,
        })
    }

    pub fn is_swa(&self, layer: u32) -> bool {
        self.swa_layers[layer as usize]
    }

    pub fn is_recurrent(&self, layer: u32) -> bool {
        self.recurrent_layers[layer as usize]
    }

    /// `llama_hparams::has_kv`.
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

    pub fn has_swa(&self) -> bool {
        self.swa_layers.iter().any(|swa| *swa)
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

    /// `n_embd_r` and `n_embd_s` from the recurrent keys (`llama-hparams.cpp`).
    fn recurrent_state(&self, n_embd: u32) -> Result<(u64, u64), MemoryError> {
        let n_embd = u64::from(n_embd);
        let wkv_head_size = u64::from(self.u32_or("wkv.head_size", 0)?);
        let token_shift_count = u64::from(self.u32_or("token_shift_count", 2)?);
        let shortconv_cache = u64::from(self.u32_or("shortconv.l_cache", 0)?);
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
            "lfm2" | "lfm2moe" => match window {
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
        let layers = match pattern {
            WindowPattern::Period {
                default,
                dense_first,
            } => {
                let period = self.header.u32(&pattern_key)?.unwrap_or(default);
                swa_pattern(n_layer, period, dense_first)
            }
            WindowPattern::PeriodOrLayers {
                default,
                dense_first,
            } => match self.header.get(&pattern_key) {
                None => swa_pattern(n_layer, default, dense_first),
                Some(anet_gguf::MetadataValue::U32(period)) => {
                    swa_pattern(n_layer, *period, dense_first)
                }
                Some(_) => self
                    .header
                    .bool_per_layer(&pattern_key, n_layer)?
                    .ok_or(MemoryError::MissingMetadata(pattern_key))?,
            },
            WindowPattern::Layers => self
                .header
                .bool_per_layer(&pattern_key, n_layer)?
                .ok_or(MemoryError::MissingMetadata(pattern_key))?,
        };
        Ok((n_swa, layers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_pattern_matches_llama_cpp() {
        assert_eq!(
            swa_pattern(6, 6, false),
            vec![true, true, true, true, true, false]
        );
        assert_eq!(swa_pattern(4, 4, true), vec![false, true, true, true]);
        assert_eq!(swa_pattern(3, 0, false), vec![true, true, true]);
        assert_eq!(swa_pattern(3, 1, false), vec![false, false, false]);
    }
}
