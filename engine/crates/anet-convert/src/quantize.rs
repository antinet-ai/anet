use crate::arguments::resolve_threads;
use crate::errors::ConvertError;
use crate::output::{NewOutput, c_path, require_file};
use std::num::NonZeroU32;
use std::path::Path;

/// The quantization types a vendor may ask for: the ones llama.cpp
/// quantizes from an F32, F16 or BF16 GGUF without an importance matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizationType {
    Q4_0,
    Q4KM,
    Q5KM,
    Q6K,
    Q8_0,
}

/// The types `tensor_requires_imatrix` in llama.cpp's `llama-quant.cpp`
/// cannot quantize without an importance matrix, refused by name so the
/// vendor learns why rather than reading an unknown-type message.
pub const IMPORTANCE_MATRIX_TYPES: [&str; 8] = [
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "Q2_K_S",
];

impl QuantizationType {
    pub fn from_name(name: &str) -> Result<Self, ConvertError> {
        let upper = name.to_ascii_uppercase();
        if IMPORTANCE_MATRIX_TYPES.contains(&upper.as_str()) {
            return Err(ConvertError::ImportanceMatrixRequired { name: upper });
        }
        match upper.as_str() {
            "Q4_0" => Ok(Self::Q4_0),
            "Q4_K_M" => Ok(Self::Q4KM),
            "Q5_K_M" => Ok(Self::Q5KM),
            "Q6_K" => Ok(Self::Q6K),
            "Q8_0" => Ok(Self::Q8_0),
            _ => Err(ConvertError::UnknownQuantizationType {
                name: name.to_string(),
            }),
        }
    }

    fn file_type(self) -> llama_cpp_sys_2::llama_ftype {
        match self {
            Self::Q4_0 => llama_cpp_sys_2::LLAMA_FTYPE_MOSTLY_Q4_0,
            Self::Q4KM => llama_cpp_sys_2::LLAMA_FTYPE_MOSTLY_Q4_K_M,
            Self::Q5KM => llama_cpp_sys_2::LLAMA_FTYPE_MOSTLY_Q5_K_M,
            Self::Q6K => llama_cpp_sys_2::LLAMA_FTYPE_MOSTLY_Q6_K,
            Self::Q8_0 => llama_cpp_sys_2::LLAMA_FTYPE_MOSTLY_Q8_0,
        }
    }
}

/// Quantizes `input` into `output` with llama.cpp's defaults for the type:
/// no requantization of an already quantized file, the output tensor
/// quantized, no importance matrix. llama.cpp writes a temporary file beside
/// `output`, which becomes `output` only when quantization succeeded and no
/// file of that name appeared meanwhile.
pub fn quantize(
    input: &Path,
    output: &Path,
    quantization: QuantizationType,
    threads: Option<NonZeroU32>,
) -> Result<(), ConvertError> {
    require_file(input)?;
    let threads = resolve_threads(threads)?;
    let destination = NewOutput::beside(output)?;
    let input_path = c_path(input)?;
    let written_path = c_path(destination.path())?;

    let mut params = unsafe { llama_cpp_sys_2::llama_model_quantize_default_params() };
    params.ftype = quantization.file_type();
    params.nthread = threads;
    let status = unsafe {
        llama_cpp_sys_2::llama_model_quantize(input_path.as_ptr(), written_path.as_ptr(), &params)
    };
    if status != 0 {
        return Err(ConvertError::QuantizeFailed {
            input: input.to_path_buf(),
            status,
        });
    }
    destination.persist()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_each_type_to_its_llama_file_type() {
        let expected = [
            ("Q4_0", 2),
            ("Q4_K_M", 15),
            ("Q5_K_M", 17),
            ("Q6_K", 18),
            ("Q8_0", 7),
        ];
        for (name, file_type) in expected {
            assert_eq!(
                QuantizationType::from_name(name).unwrap().file_type(),
                file_type
            );
        }
    }

    #[test]
    fn refuses_every_importance_matrix_type() {
        for name in IMPORTANCE_MATRIX_TYPES {
            for spelling in [name.to_string(), name.to_ascii_lowercase()] {
                let error = QuantizationType::from_name(&spelling).unwrap_err();
                assert!(
                    matches!(error, ConvertError::ImportanceMatrixRequired { name: ref refused } if refused == name),
                    "{spelling} gave {error}"
                );
            }
        }
    }

    #[test]
    fn refuses_unknown_types() {
        for name in ["Q4_K", "F16", "TQ1_0", "", "Q8"] {
            assert!(matches!(
                QuantizationType::from_name(name).unwrap_err(),
                ConvertError::UnknownQuantizationType { .. }
            ));
        }
    }
}
