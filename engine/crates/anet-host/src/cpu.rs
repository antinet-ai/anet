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
    Err(UnsupportedCpuError {
        missing,
        minimum: "The minimum supported machine is a 64-bit x86 CPU with AVX2, such as an Intel N97, N100 or N150, or a Core processor of 6th generation or later",
    })
}

#[cfg(all(
    target_arch = "aarch64",
    target_os = "linux",
    any(target_feature = "dotprod", target_feature = "fp16"),
))]
compile_error!(
    "anet-host must be compiled for the default arm64 CPU on Linux. Remove any \
     -C target-cpu or -C target-feature flag that enables dotprod or fp16: it \
     would compile out the CPU check (specs/0142)"
);

/// A Linux arm64 build's runtime is built for Armv8.2 with the dot-product
/// and half-precision instructions (specs/0142, ARM-1), so an older core,
/// such as the Cortex-A53, would die at its first such instruction.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
pub fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    let instruction_sets = [
        (
            "dotprod",
            std::arch::is_aarch64_feature_detected!("dotprod"),
        ),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
    ];
    let missing: Vec<&'static str> = instruction_sets
        .iter()
        .filter(|(_, detected)| !detected)
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(UnsupportedCpuError {
        missing,
        minimum: "The minimum supported 64-bit ARM CPU has the Armv8.2 dot-product and half-precision instructions, such as a Cortex-A55, A76 or later",
    })
}

// Other builds use their architecture's baseline, or are built for the
// machine they run on (macOS on Apple silicon), which every supported CPU
// has.
#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_os = "linux"),
)))]
pub fn ensure_supported_cpu() -> Result<(), UnsupportedCpuError> {
    Ok(())
}
