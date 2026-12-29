//! What this build of the runtime was compiled with, as the status answer
//! and the coverage records name it.

/// The processor features the runtime was compiled for, which are not
/// probes of the processor it runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RepackCpu {
    pub avx2: bool,
    pub avx512: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub matmul_int8: bool,
    pub sve: bool,
    /// The SVE vector length in bytes.
    pub sve_bytes: u32,
    /// The runtime's BLAS device is registered (specs/0155, ACC-3).
    pub blas: bool,
}

impl RepackCpu {
    pub fn of_build() -> RepackCpu {
        // SAFETY: plain C calls into anet's CPU backend that read
        // compile-time constants and one static the backend initialised.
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
}
