//! What a run of `anet-coverage headers` records of each model, and the
//! table it writes of them (specs/0192, FAM-6).

use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct FileRecord {
    pub(super) name: String,
    pub(super) file_bytes: u64,
    /// What was read of it: everything before its weights.
    pub(super) header_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ContextRecord {
    pub(super) tokens: u32,
    pub(super) cache_bytes: u64,
    pub(super) state_bytes: u64,
    pub(super) compute_bytes: u64,
}

/// What the runtime made of the headers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(super) enum RuntimeAnswer {
    SetUp {
        weights_bytes: u64,
        contexts: Vec<ContextRecord>,
    },
    /// The runtime's own reason.
    Refused { reason: String },
    /// The measuring process gave no answer, which refuses the model too
    /// (FAM-18).
    NoAnswer { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct HeaderRecord {
    pub(super) label: String,
    pub(super) reference: String,
    pub(super) files: Vec<FileRecord>,
    pub(super) architecture: Option<String>,
    /// Why the headers could not be read, where they could not.
    pub(super) not_read: Option<String>,
    pub(super) runtime: Option<RuntimeAnswer>,
    /// Why anet refuses the model before the runtime is asked, where it
    /// does.
    pub(super) anet_refuses: Option<String>,
    pub(super) seconds: f64,
}

/// What every record of one run shares.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct RunRecord {
    pub(super) recorded_at: String,
    pub(super) engine_commit: String,
    /// Together with the commit it fixes the runtime's source.
    pub(super) runtime: String,
    pub(super) os: String,
    pub(super) architecture: String,
    pub(super) threads: u32,
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn mebibytes(bytes: u64) -> String {
    format!("{} MiB", bytes.div_ceil(1 << 20))
}

/// The table of a run, one row for each model in the order of the list.
pub(super) fn table(run: &RunRecord, records: &[HeaderRecord]) -> String {
    let mut text = format!(
        "# Published models set up from their headers\n\n\
         Recorded {} with the engine at `{}` ({}), on {} {}, processor only, {} threads. \
         Only the headers were read. The cache is that of one chat, with the window only \
         where a model has one.\n\n\
         | Model | Architecture | Files | Published | Read | Runtime | Weights | Cache | anet |\n\
         |---|---|---|---|---|---|---|---|---|\n",
        run.recorded_at, run.engine_commit, run.runtime, run.os, run.architecture, run.threads
    );
    for record in records {
        let published: u64 = record.files.iter().map(|file| file.file_bytes).sum();
        let read: u64 = record.files.iter().map(|file| file.header_bytes).sum();
        let (runtime, weights, cache) = match (&record.not_read, &record.runtime) {
            (Some(reason), _) => (format!("not read: {reason}"), String::new(), String::new()),
            (
                None,
                Some(RuntimeAnswer::SetUp {
                    weights_bytes,
                    contexts,
                }),
            ) => (
                "sets it up".to_string(),
                gigabytes(*weights_bytes),
                contexts
                    .iter()
                    .map(|context| {
                        format!(
                            "{} at {}",
                            mebibytes(context.cache_bytes + context.state_bytes),
                            context.tokens
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            (None, Some(RuntimeAnswer::Refused { reason })) => {
                (format!("refused: {reason}"), String::new(), String::new())
            }
            (None, Some(RuntimeAnswer::NoAnswer { reason })) => {
                (format!("no answer: {reason}"), String::new(), String::new())
            }
            (None, None) => (String::new(), String::new(), String::new()),
        };
        let anet = match &record.anet_refuses {
            Some(reason) => format!("refuses: {reason}"),
            None if matches!(record.runtime, Some(RuntimeAnswer::SetUp { .. })) => {
                "takes it".to_string()
            }
            None if record.not_read.is_some() => String::new(),
            None => "refuses it for the runtime's reason".to_string(),
        };
        // A reason may hold the character that ends a cell.
        let cell = |text: &str| text.replace('|', "/");
        let _ = writeln!(
            text,
            "| {} | {} | {} | {} | {:.1} MB | {} | {} | {} | {} |",
            cell(&record.label),
            record
                .architecture
                .as_deref()
                .map_or(String::new(), |name| format!("`{}`", cell(name))),
            record.files.len(),
            gigabytes(published),
            read as f64 / 1e6,
            cell(&runtime),
            weights,
            cache,
            cell(&anet),
        );
    }
    text
}

/// A name for a record's file that holds nothing but letters, digits and
/// dashes.
pub(super) fn file_stem(label: &str) -> String {
    let mut stem = String::new();
    for letter in label.chars() {
        if letter.is_ascii_alphanumeric() || letter == '.' {
            stem.push(letter.to_ascii_lowercase());
        } else if !stem.ends_with('-') {
            stem.push('-');
        }
    }
    stem.trim_matches('-').to_string()
}
