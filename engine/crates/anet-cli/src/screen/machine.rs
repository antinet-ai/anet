//! The machine line of the screens (TCH-1): the processor's name and the
//! memory this command may use, each read from the machine itself. What
//! cannot be read is left out of the line rather than guessed.

use crate::output::memory_size;
use anet_host::UsableMemory;

/// "Apple M4 · 16 GB"; `None` when neither part could be read.
pub fn machine_line() -> Option<String> {
    let processor = platform::processor_name()
        .map(|raw| clean_processor_name(&raw))
        .filter(|name| !name.is_empty());
    let memory = anet_host::usable_memory().ok().map(memory_text);
    match (processor, memory) {
        (Some(processor), Some(memory)) => Some(format!("{processor} · {memory}")),
        (Some(only), None) | (None, Some(only)) => Some(only),
        (None, None) => None,
    }
}

/// A limit is written as it is set; rounded up it would promise memory the
/// models do not get.
fn memory_text(usable: UsableMemory) -> String {
    match usable.limited_by {
        Some(_) => memory_size(usable.bytes),
        None => memory_in_gigabytes(usable.bytes),
    }
}

/// Memory as a machine is sold: whole gigabytes of 2^30 bytes. Linux counts
/// a few hundred MiB less than installed, which rounding gives back.
fn memory_in_gigabytes(bytes: u64) -> String {
    let gibibytes = (bytes + (1 << 29)) >> 30;
    format!("{} GB", gibibytes.max(1))
}

/// A processor's name without the marks, clock and core counts its
/// firmware adds: "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz" becomes
/// "Intel Core i7-9750H".
fn clean_processor_name(raw: &str) -> String {
    let mut name = raw
        .replace("(R)", "")
        .replace("(r)", "")
        .replace("(TM)", "")
        .replace("(tm)", "");
    for cut_from in [" @ ", " with Radeon", " w/ Radeon"] {
        if let Some(start) = name.find(cut_from) {
            name.truncate(start);
        }
    }
    let words: Vec<&str> = name
        .split_whitespace()
        .filter(|word| *word != "CPU")
        .collect();
    let words = match words.as_slice() {
        [rest @ .., cores, "Processor"] if cores.ends_with("-Core") => rest,
        [rest @ .., "Processor"] => rest,
        all => all,
    };
    words.join(" ")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod platform {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    /// The brand string in CPUID leaves 0x80000002 to 0x80000004, the name
    /// the processor gives itself on every operating system.
    pub fn processor_name() -> Option<String> {
        const FIRST_BRAND_LEAF: u32 = 0x8000_0002;
        const LAST_BRAND_LEAF: u32 = 0x8000_0004;
        if __cpuid(0x8000_0000).eax < LAST_BRAND_LEAF {
            return None;
        }
        let mut bytes = Vec::with_capacity(48);
        for leaf in FIRST_BRAND_LEAF..=LAST_BRAND_LEAF {
            let registers = __cpuid(leaf);
            for register in [registers.eax, registers.ebx, registers.ecx, registers.edx] {
                bytes.extend_from_slice(&register.to_le_bytes());
            }
        }
        let end = bytes
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(bytes.len());
        String::from_utf8(bytes[..end].to_vec()).ok()
    }
}

#[cfg(all(
    target_os = "macos",
    not(any(target_arch = "x86", target_arch = "x86_64"))
))]
mod platform {
    /// `machdep.cpu.brand_string`, which Apple silicon answers with its
    /// chip's name ("Apple M4").
    pub fn processor_name() -> Option<String> {
        let name = c"machdep.cpu.brand_string";
        let mut size: libc::size_t = 0;
        let sized = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if sized != 0 || size == 0 {
            return None;
        }
        let mut buffer = vec![0u8; size];
        let read = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                buffer.as_mut_ptr().cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if read != 0 {
            return None;
        }
        buffer.truncate(size);
        let end = buffer
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(buffer.len());
        String::from_utf8(buffer[..end].to_vec()).ok()
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(target_arch = "x86", target_arch = "x86_64"))
))]
mod platform {
    /// An ARM processor names no model in `/proc/cpuinfo`; the board's
    /// device tree names the machine ("Raspberry Pi 5 Model B Rev 1.0").
    pub fn processor_name() -> Option<String> {
        let model = std::fs::read("/proc/device-tree/model").ok()?;
        let end = model
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(model.len());
        String::from_utf8(model[..end].to_vec()).ok()
    }
}

#[cfg(not(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_os = "macos",
    target_os = "linux",
    target_os = "android"
)))]
mod platform {
    pub fn processor_name() -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processor_names_lose_their_marks_clocks_and_core_counts() {
        for (raw, clean) in [
            (
                "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz",
                "Intel Core i7-9750H",
            ),
            (
                "12th Gen Intel(R) Core(TM) i5-12400",
                "12th Gen Intel Core i5-12400",
            ),
            (
                "AMD Ryzen 5 4500U with Radeon Graphics         ",
                "AMD Ryzen 5 4500U",
            ),
            (
                "AMD Ryzen 7 5800X 8-Core Processor            ",
                "AMD Ryzen 7 5800X",
            ),
            ("AMD EPYC 7763 64-Core Processor", "AMD EPYC 7763"),
            (
                "       Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz",
                "Intel Xeon E5-2680 v4",
            ),
            ("Intel(R) Celeron(R) N5105 @ 2.00GHz", "Intel Celeron N5105"),
            ("Apple M4", "Apple M4"),
        ] {
            assert_eq!(clean_processor_name(raw), clean, "{raw:?}");
        }
    }

    #[test]
    fn memory_is_counted_in_whole_gigabytes() {
        assert_eq!(memory_in_gigabytes(16 << 30), "16 GB");
        // An 8 GB Linux machine's MemTotal: about 7.6 GiB.
        assert_eq!(memory_in_gigabytes(8_160_000_000), "8 GB");
        assert_eq!(memory_in_gigabytes((7 << 30) + (1 << 28)), "7 GB");
        assert_eq!(memory_in_gigabytes(1 << 20), "1 GB");
    }

    #[test]
    fn a_limit_is_never_rounded_up() {
        for (bytes, text) in [
            (3 << 30, "3 GB"),
            ((2 << 30) + (900 << 20), "2.8 GB"),
            (512 << 20, "512 MB"),
        ] {
            let limited = UsableMemory {
                bytes,
                limited_by: Some("memory.max".into()),
            };
            assert_eq!(memory_text(limited), text);
        }
        let whole_machine = UsableMemory {
            bytes: 8_160_000_000,
            limited_by: None,
        };
        assert_eq!(memory_text(whole_machine), "8 GB");
    }

    #[test]
    fn this_machine_has_a_line() {
        let line = machine_line().expect("the test machine names its memory");
        assert!(line.ends_with(" GB") || line.ends_with(" MB"), "{line}");
    }
}
