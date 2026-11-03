//! The CPU floor of specs/0001, checked before any native inference code
//! runs. Both runtimes are built for the same x86 instruction sets: the runtime
//! by the pins in `engine/.cargo/config.toml`, and OpenVINO 2026 by its own
//! AVX2 minimum (specs/0005).

use crate::errors::UnsupportedCpuError;

// `is_x86_feature_detected!` answers true without asking the CPU for any
// feature enabled at compile time, and the compiler may use such a feature
// before the check runs, so the check below only works when none of them is.
// x86_64 Android is exempt for SSE4.2 and POPCNT because its ABI requires them.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(
        all(
            any(target_feature = "sse4.2", target_feature = "popcnt"),
            not(all(target_arch = "x86_64", target_os = "android")),
        ),
        target_feature = "avx",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "lzcnt",
    ),
))]
compile_error!(
    "anet-host must be compiled for the target's default x86 CPU. Remove any \
     -C target-cpu or -C target-feature flag that enables SSE4.2, POPCNT, AVX, \
     AVX2, FMA, F16C, BMI1, BMI2 or LZCNT: it would compile out the CPU check and \
     override the runtime instruction-set pins (specs/0001-cpu-floor)"
);

/// The runtime is built for exactly these instruction sets (see
/// engine/.cargo/config.toml), so on an older CPU its first vector
/// instruction would kill the process instead of returning an error. POPCNT,
/// BMI1 and LZCNT are listed because MSVC's /arch:AVX2 may also emit them.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    let instruction_sets = [
        ("SSE4.2", std::arch::is_x86_feature_detected!("sse4.2")),
        ("POPCNT", std::arch::is_x86_feature_detected!("popcnt")),
        ("AVX", std::arch::is_x86_feature_detected!("avx")),
        ("AVX2", std::arch::is_x86_feature_detected!("avx2")),
        ("FMA", std::arch::is_x86_feature_detected!("fma")),
        ("F16C", std::arch::is_x86_feature_detected!("f16c")),
        ("BMI1", std::arch::is_x86_feature_detected!("bmi1")),
        ("BMI2", std::arch::is_x86_feature_detected!("bmi2")),
        ("LZCNT", std::arch::is_x86_feature_detected!("lzcnt")),
    ];
    let missing: Vec<&'static str> = instruction_sets
        .iter()
        .filter(|(_, detected)| !detected)
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(UnsupportedCpuError { missing })
}

// The pinned instruction sets are x86 ones. Builds for other architectures
// use that architecture's baseline, which every supported CPU has.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    Ok(())
}
