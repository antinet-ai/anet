use anet_trust::errors::SecurityLogError;
use anet_trust::security_log::{self, LogHead};
use anet_trust::{InitialKey, SecurityLog, SecurityLogConfig, Sha256Digest};
use std::fs;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage:
  anet-audit create <log directory>
  anet-audit export <log directory> --from <first record> --to <last record> --out <file>
  anet-audit verify <records file> --key-file <file holding the initial key as hex> [--head <record>:<hash>]

`create` prints the initial key once; store it off the machine, because
nothing on the machine can produce it again and `verify` needs it.";

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error(transparent)]
    SecurityLog(#[from] SecurityLogError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{}", export_failure_message(path, source, cleanup.as_ref()))]
    ExportFailed {
        path: PathBuf,
        #[source]
        source: Box<SecurityLogError>,
        cleanup: Option<std::io::Error>,
    },
}

fn export_failure_message(
    path: &Path,
    source: &SecurityLogError,
    cleanup: Option<&std::io::Error>,
) -> String {
    match cleanup {
        None => format!(
            "The export failed and the partial file {} was removed: {source}",
            path.display()
        ),
        Some(cleanup) => format!(
            "The export failed ({source}), and the partial file {} could not be removed and must not be used: {cleanup}",
            path.display()
        ),
    }
}

fn io_error_for_log(
    action: &'static str,
    path: &Path,
) -> impl FnOnce(std::io::Error) -> SecurityLogError {
    let path = path.to_path_buf();
    move |source| SecurityLogError::Io {
        action,
        path,
        source,
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-audit: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [command, directory] if command == "create" => create(Path::new(directory)),
        [command, directory, options @ ..] if command == "export" => {
            export(Path::new(directory), options)
        }
        [command, records, options @ ..] if command == "verify" => {
            verify(Path::new(records), options)
        }
        _ => Err(CliError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
}

fn create(directory: &Path) -> Result<(), CliError> {
    let (log, initial_key) = SecurityLog::create(SecurityLogConfig::new(directory))?;
    let head = log.head()?;
    println!("{}", *initial_key.to_hex());
    eprintln!(
        "anet-audit: created the security log at {} (log id {}, head {}:{})",
        log.directory().display(),
        initial_key.log_id(),
        head.seq,
        head.hash
    );
    Ok(())
}

fn export(directory: &Path, options: &[String]) -> Result<(), CliError> {
    let options = ExportOptions::parse(options)?;
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&options.output)
        .map_err(io_error("create", &options.output))?;
    let exported = security_log::export_records(directory, options.from, options.to, &mut output)
        .and_then(|written| {
            output
                .sync_all()
                .map(|()| written)
                .map_err(io_error_for_log("sync", &options.output))
        });
    let written = match exported {
        Ok(written) => written,
        Err(source) => {
            // A partial export must not be mistaken for a complete one, so
            // it is removed before the failure is reported.
            drop(output);
            let cleanup = fs::remove_file(&options.output).err();
            return Err(CliError::ExportFailed {
                path: options.output,
                source: Box::new(source),
                cleanup,
            });
        }
    };
    eprintln!(
        "anet-audit: exported {written} records to {}",
        options.output.display()
    );
    Ok(())
}

fn verify(records: &Path, options: &[String]) -> Result<(), CliError> {
    let options = VerifyOptions::parse(options)?;
    let key_text =
        fs::read_to_string(&options.key_file).map_err(io_error("read", &options.key_file))?;
    let initial_key = InitialKey::from_hex(&key_text)?;
    let file = fs::File::open(records).map_err(io_error("open", records))?;
    let verified = security_log::verify(BufReader::new(file), &initial_key, options.head)?;
    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "verified records {} to {} (head hash {})",
        verified.first_seq, verified.head.seq, verified.head.hash
    )
    .map_err(io_error("write to", Path::new("standard output")))?;
    for seq in &verified.clock_went_backwards_at {
        writeln!(
            stdout,
            "note: the clock went backwards before record {seq}; the sequence number is the order of record"
        )
        .map_err(io_error("write to", Path::new("standard output")))?;
    }
    Ok(())
}

struct ExportOptions {
    from: u64,
    to: u64,
    output: PathBuf,
}

impl ExportOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut from = None;
        let mut to = None;
        let mut output = None;
        for (flag, value) in option_pairs(options)? {
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--from" => set_once(&mut from, parse_record_number(flag, value)?, duplicate)?,
                "--to" => set_once(&mut to, parse_record_number(flag, value)?, duplicate)?,
                "--out" => set_once(&mut output, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        let missing = |flag: &str| CliError::Usage(format!("{flag} is required"));
        Ok(Self {
            from: from.ok_or_else(|| missing("--from"))?,
            to: to.ok_or_else(|| missing("--to"))?,
            output: output.ok_or_else(|| missing("--out"))?,
        })
    }
}

struct VerifyOptions {
    key_file: PathBuf,
    head: Option<LogHead>,
}

impl VerifyOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut key_file = None;
        let mut head = None;
        for (flag, value) in option_pairs(options)? {
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--key-file" => set_once(&mut key_file, PathBuf::from(value), duplicate)?,
                "--head" => set_once(&mut head, parse_head(flag, value)?, duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        Ok(Self {
            key_file: key_file
                .ok_or_else(|| CliError::Usage("--key-file is required".to_string()))?,
            head,
        })
    }
}

fn option_pairs(options: &[String]) -> Result<Vec<(&String, &String)>, CliError> {
    let mut pairs = Vec::new();
    let mut remaining = options.iter();
    while let Some(flag) = remaining.next() {
        let value = remaining
            .next()
            .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
        pairs.push((flag, value));
    }
    Ok(pairs)
}

fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    duplicate: impl FnOnce() -> CliError,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(duplicate());
    }
    *slot = Some(value);
    Ok(())
}

fn parse_record_number(flag: &str, value: &str) -> Result<u64, CliError> {
    value
        .parse::<u64>()
        .map_err(|_| CliError::Usage(format!("{flag} {value:?} is not a whole number")))
}

/// `<record>:<hash>`, as `create` and `log_opened` records print the head.
fn parse_head(flag: &str, value: &str) -> Result<LogHead, CliError> {
    let (seq, hash) = value
        .split_once(':')
        .ok_or_else(|| CliError::Usage(format!("{flag} {value:?} is not <record>:<hash>")))?;
    Ok(LogHead {
        seq: parse_record_number(flag, seq)?,
        hash: hash.parse::<Sha256Digest>().map_err(|_| {
            CliError::Usage(format!(
                "{flag} {value:?} does not end with a SHA-256 hash in hex"
            ))
        })?,
    })
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> CliError {
    let path = path.to_path_buf();
    move |source| CliError::Io {
        action,
        path,
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments
            .iter()
            .map(|argument| argument.to_string())
            .collect()
    }

    fn private_directory(path: &Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        }
        #[cfg(windows)]
        {
            let account = anet_trust::windows_security::current_account_sid().unwrap();
            anet_trust::windows_security::create_store_root(path, &account).unwrap();
        }
    }

    /// LOG-4 and LOG-12 end to end: a log is created, exported and verified
    /// with the key `create` printed, and verifying against the wrong head
    /// or a changed record fails.
    #[test]
    fn create_export_and_verify_work_together() {
        let workspace = anet_test_support::private_temp_dir();
        let log_directory = workspace.path().join("log");
        private_directory(&log_directory);

        let (log, initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let head = log.head().unwrap();
        drop(log);
        let key_file = workspace.path().join("initial-key.hex");
        fs::write(&key_file, format!("{}\n", *initial_key.to_hex())).unwrap();
        let export_file = workspace.path().join("export.jsonl");

        run(&strings(&[
            "export",
            log_directory.to_str().unwrap(),
            "--from",
            "1",
            "--to",
            "1",
            "--out",
            export_file.to_str().unwrap(),
        ]))
        .unwrap();
        run(&strings(&[
            "verify",
            export_file.to_str().unwrap(),
            "--key-file",
            key_file.to_str().unwrap(),
            "--head",
            &format!("{}:{}", head.seq, head.hash),
        ]))
        .unwrap();

        let wrong_head = format!("{}:{}", head.seq + 1, head.hash);
        let result = run(&strings(&[
            "verify",
            export_file.to_str().unwrap(),
            "--key-file",
            key_file.to_str().unwrap(),
            "--head",
            &wrong_head,
        ]));
        assert!(matches!(
            result,
            Err(CliError::SecurityLog(SecurityLogError::HeadMismatch { .. }))
        ));

        let exported = fs::read_to_string(&export_file).unwrap();
        fs::write(&export_file, exported.replace("log_created", "log_removed")).unwrap();
        let result = run(&strings(&[
            "verify",
            export_file.to_str().unwrap(),
            "--key-file",
            key_file.to_str().unwrap(),
        ]));
        assert!(matches!(
            result,
            Err(CliError::SecurityLog(
                SecurityLogError::RecordRejected { .. }
            ))
        ));
    }

    /// LOG-12 at the command line: a range the log does not hold fails
    /// and leaves no partial file behind.
    #[test]
    fn failed_export_leaves_no_file() {
        let workspace = anet_test_support::private_temp_dir();
        let log_directory = workspace.path().join("log");
        private_directory(&log_directory);
        let (log, _key) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        drop(log);
        let export_file = workspace.path().join("export.jsonl");
        let result = run(&strings(&[
            "export",
            log_directory.to_str().unwrap(),
            "--from",
            "1",
            "--to",
            "5",
            "--out",
            export_file.to_str().unwrap(),
        ]));
        assert!(
            matches!(
                result,
                Err(CliError::ExportFailed {
                    ref source,
                    cleanup: None,
                    ..
                }) if matches!(**source, SecurityLogError::RangeIncomplete { .. })
            ),
            "{result:?}"
        );
        assert!(!export_file.exists());
    }

    #[test]
    fn missing_and_unknown_options_are_reported() {
        for arguments in [
            vec!["export", "dir", "--from", "1"],
            vec![
                "export", "dir", "--from", "1", "--to", "2", "--out", "x", "--to", "3",
            ],
            vec!["verify", "file", "--head", "1:abc"],
            vec!["verify", "file", "--key-file", "k", "--bogus", "1"],
            vec!["nothing"],
        ] {
            let result = run(&strings(&arguments));
            assert!(
                matches!(result, Err(CliError::Usage(_))),
                "{arguments:?} did not fail with a usage error"
            );
        }
    }
}
