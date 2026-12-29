//! What a model file says about itself, for the people and apps that list
//! models (specs/0156, CMD-15): its family, how many parameters it has,
//! how they are quantized and how much context it was trained for.

use crate::{GgufError, GgufHeader, TensorType};
use std::collections::BTreeMap;

const ARCHITECTURE_KEY: &str = "general.architecture";
const FILE_TYPE_KEY: &str = "general.file_type";
/// Set in a file type the converter guessed from the tensors.
const GUESSED_FILE_TYPE: u32 = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDescription {
    /// The architecture's name, such as `qwen3`.
    pub family: String,
    pub parameters: u64,
    /// The published name of the file's quantization, such as `Q4_K_M`.
    pub quantization: String,
    /// `None` when the file states none.
    pub context_length: Option<u32>,
    /// The width of the model's input vectors; `None` when the file states
    /// none.
    pub embedding_length: Option<u32>,
}

impl ModelDescription {
    pub fn of_header(header: &GgufHeader) -> Result<Self, GgufError> {
        let family = header
            .string(ARCHITECTURE_KEY)?
            .ok_or_else(|| GgufError::MissingKey(ARCHITECTURE_KEY.to_string()))?
            .to_string();
        let mut parameters = 0u64;
        for tensor in &header.tensors {
            let elements = tensor
                .dims
                .iter()
                .try_fold(1u64, |product, dimension| product.checked_mul(*dimension))
                .ok_or(GgufError::SizeOverflow)?;
            parameters = parameters
                .checked_add(elements)
                .ok_or(GgufError::SizeOverflow)?;
        }
        let stated = header
            .u32(FILE_TYPE_KEY)?
            .and_then(|file_type| file_type_name(file_type & !GUESSED_FILE_TYPE));
        let quantization = match stated {
            Some(name) => name.to_string(),
            None => most_common_type(header).to_string(),
        };
        let context_length = header.u32(&format!("{family}.context_length"))?;
        let embedding_length = header.u32(&format!("{family}.embedding_length"))?;
        Ok(Self {
            family,
            parameters,
            quantization,
            context_length,
            embedding_length,
        })
    }

    /// The parameter count as model names write it, such as `4B` or `751.6M`.
    pub fn parameter_size(&self) -> String {
        const UNITS: [(u64, &str); 3] = [(1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")];
        for (unit, suffix) in UNITS {
            if self.parameters >= unit {
                let tenths = self.parameters.saturating_add(unit / 20) / (unit / 10);
                return if tenths.is_multiple_of(10) {
                    format!("{}{suffix}", tenths / 10)
                } else {
                    format!("{}.{}{suffix}", tenths / 10, tenths % 10)
                };
            }
        }
        self.parameters.to_string()
    }
}

/// The type that holds the most bytes, for a file that names no file type.
fn most_common_type(header: &GgufHeader) -> &'static str {
    let mut bytes_by_type: BTreeMap<&'static str, u64> = BTreeMap::new();
    for tensor in &header.tensors {
        let bytes = bytes_by_type.entry(tensor.anet_type.name()).or_default();
        *bytes = bytes.saturating_add(tensor.bytes);
    }
    bytes_by_type
        .into_iter()
        .max_by_key(|(_, bytes)| *bytes)
        .map_or(TensorType::F32.name(), |(name, _)| name)
}

/// The published names of the runtime's file types (`lm_ftype` in `lm.h`).
/// The gaps are types the runtime removed.
fn file_type_name(file_type: u32) -> Option<&'static str> {
    Some(match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MetadataValue, TensorInfo};

    fn header(metadata: &[(&str, MetadataValue)], tensors: &[(&[u64], TensorType)]) -> GgufHeader {
        GgufHeader {
            version: 3,
            alignment: 32,
            metadata: metadata
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect(),
            tensors: tensors
                .iter()
                .enumerate()
                .map(|(index, (dims, anet_type))| TensorInfo {
                    name: format!("tensor.{index}"),
                    dims: dims.to_vec(),
                    anet_type: *anet_type,
                    offset: 0,
                    bytes: dims.iter().product(),
                })
                .collect(),
            data_offset: 0,
            data_size: 0,
            files: Vec::new(),
        }
    }

    #[test]
    fn a_header_is_described_by_what_it_states() {
        let described = ModelDescription::of_header(&header(
            &[
                (
                    "general.architecture",
                    MetadataValue::String("qwen3".into()),
                ),
                ("general.file_type", MetadataValue::U32(15)),
                ("qwen3.context_length", MetadataValue::U32(40_960)),
                ("qwen3.embedding_length", MetadataValue::U32(2_560)),
            ],
            &[
                (&[1_000, 2_000], TensorType::Q4K),
                (&[1_000], TensorType::F32),
            ],
        ))
        .unwrap();
        assert_eq!(
            described,
            ModelDescription {
                family: "qwen3".to_string(),
                parameters: 2_001_000,
                quantization: "Q4_K_M".to_string(),
                context_length: Some(40_960),
                embedding_length: Some(2_560),
            }
        );
    }

    #[test]
    fn a_file_without_a_known_type_is_named_by_its_largest_one() {
        let architecture = ("general.architecture", MetadataValue::String("bert".into()));
        let tensors: [(&[u64], TensorType); 2] =
            [(&[8], TensorType::F32), (&[64], TensorType::Q8_0)];
        for metadata in [
            vec![architecture.clone()],
            vec![
                architecture.clone(),
                ("general.file_type", MetadataValue::U32(5)),
            ],
        ] {
            let described = ModelDescription::of_header(&header(&metadata, &tensors)).unwrap();
            assert_eq!(described.quantization, TensorType::Q8_0.name());
            assert_eq!(described.context_length, None);
        }
        assert!(matches!(
            ModelDescription::of_header(&header(&[], &tensors)),
            Err(GgufError::MissingKey(_))
        ));
    }

    #[test]
    fn a_parameter_count_is_written_as_model_names_write_it() {
        for (parameters, written) in [
            (999, "999"),
            (33_212_160, "33.2M"),
            (751_632_384, "751.6M"),
            (4_000_000_000, "4B"),
            (8_190_735_360, "8.2B"),
        ] {
            let described = ModelDescription {
                family: String::new(),
                parameters,
                quantization: String::new(),
                context_length: None,
                embedding_length: None,
            };
            assert_eq!(described.parameter_size(), written);
        }
    }
}
