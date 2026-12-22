//! What a command prints on its standard output, and how it writes sizes
//! and times (specs/0156, CMD-5, CMD-16).

use crate::CliError;
use std::fmt::Display;
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

/// Prints one line of a command's result.
pub fn print_line(line: impl Display) -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{line}")
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

/// A reader that has closed the pipe, such as `head` with its fill, ends
/// the command without a message; anything else is a failure to report.
pub fn stdout_error(source: std::io::Error) -> CliError {
    if source.kind() == std::io::ErrorKind::BrokenPipe {
        return CliError::OutputClosed;
    }
    CliError::Io {
        action: "write to",
        path: PathBuf::from("standard output"),
        source,
    }
}

/// A file's size as file managers write it: 484 MB, 2.5 GB.
pub fn file_size(bytes: u64) -> String {
    scaled(bytes, 1000)
}

/// Memory as computers are sold with it: the 16 GB of a 16 GB machine.
pub fn memory_size(bytes: u64) -> String {
    scaled(bytes, 1024)
}

fn scaled(bytes: u64, step: u64) -> String {
    let (kilo, mega, giga) = (step, step * step, step * step * step);
    if bytes >= giga {
        let tenths = bytes / (giga / 10);
        if tenths >= 100 || tenths.is_multiple_of(10) {
            format!("{} GB", tenths / 10)
        } else {
            format!("{}.{} GB", tenths / 10, tenths % 10)
        }
    } else if bytes >= mega {
        format!("{} MB", bytes / mega)
    } else if bytes >= kilo {
        format!("{} KB", bytes / kilo)
    } else {
        format!("{bytes} B")
    }
}

/// A length of time in its largest whole unit, such as 42 s or 3 min.
pub fn time_span(span: Duration) -> String {
    const MINUTE: u64 = 60;
    const HOUR: u64 = 60 * MINUTE;
    const DAY: u64 = 24 * HOUR;
    match span.as_secs() {
        seconds if seconds < MINUTE => format!("{seconds} s"),
        seconds if seconds < HOUR => format!("{} min", seconds / MINUTE),
        seconds if seconds < DAY => format!("{} h", seconds / HOUR),
        seconds if seconds < 2 * DAY => "1 day".to_string(),
        seconds => format!("{} days", seconds / DAY),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_times_are_written_for_a_person() {
        for (bytes, written) in [
            (0, "0 B"),
            (1_500, "1 KB"),
            (484_220_320, "484 MB"),
            (2_497_280_960, "2.4 GB"),
            (3_000_000_000, "3 GB"),
            (13_793_441_244, "13 GB"),
        ] {
            assert_eq!(file_size(bytes), written);
        }
        assert_eq!(memory_size(16 << 30), "16 GB");
        assert_eq!(memory_size(2_266 << 20), "2.2 GB");
        assert_eq!(memory_size(512 << 20), "512 MB");
        for (seconds, written) in [
            (0, "0 s"),
            (59, "59 s"),
            (185, "3 min"),
            (7_300, "2 h"),
            (90_000, "1 day"),
            (400_000, "4 days"),
        ] {
            assert_eq!(time_span(Duration::from_secs(seconds)), written);
        }
    }

    #[test]
    fn a_closed_pipe_is_told_apart_from_a_failure() {
        let closed = std::io::Error::from(std::io::ErrorKind::BrokenPipe);
        assert!(matches!(stdout_error(closed), CliError::OutputClosed));
        let full = std::io::Error::from(std::io::ErrorKind::StorageFull);
        assert!(matches!(stdout_error(full), CliError::Io { .. }));
    }
}
