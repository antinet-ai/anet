//! How much memory and how many threads the engine may use when the command
//! names neither (specs/0157, specs/0193, specs/0194).

use crate::{CliError, io_error};
use std::num::NonZeroU32;
use std::path::Path;

/// A personal site leaves the rest to the operating system and the person's
/// other work.
const PERSONAL_PERCENT: u64 = 75;
/// Any other site may share its machine with software that comes first.
const SHARED_PERCENT: u64 = 50;

/// The memory of `anet serve` in MiB: `chosen` when the command names it,
/// else a share of what this process may use.
pub fn memory_mib(chosen: Option<u64>, personal: bool) -> Result<u64, CliError> {
    if let Some(memory_mib) = chosen {
        return Ok(memory_mib);
    }
    let usable = anet_host::usable_memory().map_err(unknown_memory("anet serve"))?;
    if let Some(file) = &usable.limited_by {
        tracing::info!(
            limit_bytes = usable.bytes,
            file = %file.display(),
            "the engine's memory follows a limit below the machine's memory"
        );
    }
    Ok(share_mib(usable.bytes, personal))
}

/// The memory of the system service in MiB, which runs under other limits
/// than the shell that installs it.
#[cfg(any(target_os = "linux", windows))]
pub fn system_service_memory_mib(chosen: Option<u64>) -> Result<u64, CliError> {
    if let Some(memory_mib) = chosen {
        return Ok(memory_mib);
    }
    let usable = anet_host::usable_memory_of_the_installed_service()
        .map_err(unknown_memory("anet service install"))?;
    Ok(share_mib(usable.bytes, false))
}

fn unknown_memory(command: &'static str) -> impl FnOnce(std::io::Error) -> CliError {
    move |error| {
        CliError::Failed(format!(
            "cannot tell how much memory the engine may use: {error}; `{command} --memory-mib <n>` sets it by hand"
        ))
    }
}

fn share_mib(usable_bytes: u64, personal: bool) -> u64 {
    let percent = if personal {
        PERSONAL_PERCENT
    } else {
        SHARED_PERCENT
    };
    (usable_bytes >> 20) * percent / 100
}

/// The threads of `anet serve`: `chosen` when the command names them, else
/// all cores but one. Where there is only one, a personal site takes it and
/// any other site has to say so (specs/0194, OCS-3 and OCS-4).
pub fn threads(chosen: Option<u32>, personal: bool) -> Result<NonZeroU32, CliError> {
    threads_of(chosen, personal)
}

/// The threads of the system service. On Linux its whole control group gives
/// way to other software, so it may take the only core.
#[cfg(any(target_os = "linux", windows))]
pub fn system_service_threads(chosen: Option<u32>) -> Result<NonZeroU32, CliError> {
    threads_of(chosen, cfg!(target_os = "linux"))
}

fn threads_of(chosen: Option<u32>, may_take_the_only_core: bool) -> Result<NonZeroU32, CliError> {
    match chosen {
        Some(threads) => NonZeroU32::new(threads)
            .ok_or_else(|| CliError::Usage("--threads must be at least 1".to_string())),
        None => {
            let cores = anet_host::cores_of_this_process().map_err(io_error(
                "read the core count of",
                Path::new("this machine"),
            ))?;
            default_threads(cores, may_take_the_only_core)
        }
    }
}

fn default_threads(
    cores: NonZeroU32,
    may_take_the_only_core: bool,
) -> Result<NonZeroU32, CliError> {
    if cores == NonZeroU32::MIN && !may_take_the_only_core {
        return Err(CliError::Failed(
            "the engine counts one core here and would share it with this machine's other software; add `--threads 1` to allow that"
                .to_string(),
        ));
    }
    Ok(anet_host::most_threads_of(cores))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_a_share_of_the_machine_unless_the_command_names_it() {
        for (installed_gib, personal, shared) in
            [(4, 3_072, 2_048), (8, 6_144, 4_096), (64, 49_152, 32_768)]
        {
            assert_eq!(share_mib(installed_gib << 30, true), personal);
            assert_eq!(share_mib(installed_gib << 30, false), shared);
        }
        assert_eq!(memory_mib(Some(2_048), true).unwrap(), 2_048);
        assert_eq!(memory_mib(Some(2_048), false).unwrap(), 2_048);
    }

    /// OCS-3, OCS-4
    #[test]
    fn a_site_takes_the_only_core_when_it_is_personal_or_says_so() {
        let cores = |count| NonZeroU32::new(count).unwrap();
        for personal in [true, false] {
            for (counted, threads) in [(2, 1), (8, 7)] {
                assert_eq!(
                    default_threads(cores(counted), personal).unwrap(),
                    cores(threads)
                );
            }
            assert_eq!(threads(Some(1), personal).unwrap(), cores(1));
            assert!(matches!(
                threads(Some(0), personal),
                Err(CliError::Usage(_))
            ));
        }
        assert_eq!(default_threads(cores(1), true).unwrap(), cores(1));
        let refusal = default_threads(cores(1), false).unwrap_err();
        assert_eq!(
            refusal.to_string(),
            "the engine counts one core here and would share it with this machine's other software; add `--threads 1` to allow that"
        );
    }
}
