//! How much memory and how many threads the engine may use when the command
//! names neither (specs/0004, specs/0157, specs/0193).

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
    let usable = anet_host::usable_memory_of_system_services()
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

/// One thread fewer than the cores, never fewer than one, as the engine's
/// own tests choose (specs/0004).
pub fn default_threads() -> Result<NonZeroU32, CliError> {
    let cores = std::thread::available_parallelism().map_err(io_error(
        "read the core count of",
        Path::new("this machine"),
    ))?;
    let threads = u32::try_from(cores.get().saturating_sub(1).max(1)).unwrap_or(1);
    Ok(NonZeroU32::new(threads).unwrap_or(NonZeroU32::MIN))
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
}
