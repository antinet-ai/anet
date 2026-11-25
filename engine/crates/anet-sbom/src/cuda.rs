//! The CUDA parts of a CUDA release as bill-of-materials components (specs/0106, CRL-5): the CUDA
//! runtime and cuBLAS, linked statically into the executables, and the oldest CUDA version the
//! site's NVIDIA driver must support.

#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("--cuda-toolkit {0:?} is not a version of three numbers such as 13.4.92")]
    Toolkit(String),
    #[error("--cuda-driver-minimum {0:?} is not a CUDA version of two numbers such as 13.0")]
    DriverMinimum(String),
}

/// What a CUDA release states about CUDA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaRelease {
    pub toolkit_version: String,
    pub driver_minimum: String,
}

fn is_dotted_numbers(text: &str, parts: usize) -> bool {
    let pieces: Vec<&str> = text.split('.').collect();
    pieces.len() == parts
        && pieces
            .iter()
            .all(|piece| !piece.is_empty() && piece.chars().all(|c| c.is_ascii_digit()))
}

impl CudaRelease {
    pub fn parse(toolkit_version: &str, driver_minimum: &str) -> Result<Self, CudaError> {
        if !is_dotted_numbers(toolkit_version, 3) {
            return Err(CudaError::Toolkit(toolkit_version.to_string()));
        }
        if !is_dotted_numbers(driver_minimum, 2) {
            return Err(CudaError::DriverMinimum(driver_minimum.to_string()));
        }
        Ok(Self {
            toolkit_version: toolkit_version.to_string(),
            driver_minimum: driver_minimum.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_must_be_plain_dotted_numbers() {
        let parsed = CudaRelease::parse("13.4.92", "13.0").unwrap();
        assert_eq!(parsed.toolkit_version, "13.4.92");
        assert_eq!(parsed.driver_minimum, "13.0");
        assert!(CudaRelease::parse("13.4", "13.0").is_err());
        assert!(CudaRelease::parse("13.4.92", "13").is_err());
        assert!(CudaRelease::parse("13.4.x", "13.0").is_err());
        assert!(CudaRelease::parse("13.4.92", "13.0 ").is_err());
    }
}
