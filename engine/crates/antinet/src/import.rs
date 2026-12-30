//! Importing a language or embedding model (specs/0067, TMF-9): the file,
//! its projector and its drafter go over the connection after a JSON description, read
//! from disk in pieces so a model of many gigabytes never sits in memory.

use crate::connection::RequestBody;
use crate::errors::AntinetError;
use crate::{Client, read};
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::{Body, Frame};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::mpsc;

const IMPORT_PATH: &str = "/v1/models/import";
const MODEL_FIT_PATH: &str = "/v1/models/fit";
const DRAFTER_IMPORT_PATH: &str = "/v1/models/import/drafter";
const PROJECTOR_IMPORT_PATH: &str = "/v1/models/import/projector";
const DESCRIPTION_LENGTH_HEADER: &str = "x-anet-model-header-bytes";
const MODEL_FILE: &str = "model.gguf";
const PROJECTOR_FILE: &str = "mmproj.gguf";
const DRAFTER_FILE: &str = "draft.gguf";
/// A board model's files (specs/0133 BDG-12): the entry by its format, and its ports.
const BOARD_RUNTIME_FILE: &str = "model.tflite";
const BOARD_TREES_FILE: &str = "model.micro-trees";
const BOARD_PORTS_FILE: &str = "ports.json";
const PIECE_BYTES: usize = 1 << 20;
/// Pieces read ahead of the connection, so reading and sending overlap
/// without holding more than a few megabytes.
const PIECES_AHEAD: usize = 4;

/// The start of a model file, up to its weights, and the size of all of it.
#[derive(Clone, Debug)]
pub struct FileHeader {
    pub bytes: Vec<u8>,
    pub file_bytes: u64,
}

/// What `Client::judge_model` asks.
#[derive(Clone, Debug, Default)]
pub struct ModelQuestion {
    /// The name the model is or would be stored under.
    pub name: String,
    /// The model's files in order; none for a model the store holds.
    pub files: Vec<FileHeader>,
    /// At most one of the two that would go with the model.
    pub drafter: Option<FileHeader>,
    pub projector: Option<FileHeader>,
}

/// What `Client::import_model` sends: a GGUF model, its name, version and
/// role, and an optional projector and drafter.
#[derive(Debug, Clone)]
pub struct ModelImport {
    pub model: PathBuf,
    /// A split model's further parts, in order after `model`, which is its
    /// first part (specs/0154, SPL-8). Empty for a model in one file.
    pub parts: Vec<PathBuf>,
    pub name: String,
    /// `None` takes the store's next free version, which the answer names.
    pub version: Option<u64>,
    /// `explanation`, `embedding`, `reranking` or `micro-chat`; `None` takes
    /// the role the model file's header shows (specs/0149, RRK-1).
    pub role: Option<String>,
    pub projector: Option<PathBuf>,
    /// The block drafter of an explanation model (specs/0146, BDS-3).
    pub drafter: Option<PathBuf>,
    /// A task's model that runs on a board: the service adds the device signature (specs/0133).
    pub for_board: bool,
    /// The board model's inputs and outputs, required with `for_board`.
    pub ports: Option<PathBuf>,
    /// Where a downloaded or copied model came from, for the service to
    /// check the file against and log (specs/0147, TWI-15).
    pub source: Option<ModelSource>,
}

/// A model's origin as `anet pull` or `anet import --from-ollama` found it:
/// its address, its SHA-256, whether that digest came from the signed
/// catalog (`signed-catalog`), its publisher (`publisher`) or the file's
/// name in a local store (`local-copy`), and its licence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSource {
    pub url: String,
    pub sha256: String,
    pub digest_source: String,
    pub licence: Option<String>,
    /// A split model's further parts, in order, each with its own address
    /// and SHA-256; `url` and `sha256` are the first part's (specs/0154).
    pub parts: Vec<ModelSourcePart>,
    /// The drafter pulled with the model (specs/0174, DRM-20).
    pub drafter: Option<ModelSourcePart>,
    /// The projector that goes with the model (specs/0178, WPM-23).
    pub projector: Option<ModelSourcePart>,
    /// The raw pieces that were joined into the model file, in order;
    /// `sha256` is then the joined file's (WPM-12).
    pub pieces: Vec<ModelSourcePiece>,
}

/// One raw piece of a model file, with its own address and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSourcePiece {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

impl ModelSource {
    /// `parts`, `drafter`, `projector` and `pieces` are sent only where
    /// there is one, so a service from before specs/0154, specs/0174 or
    /// specs/0178 still takes the rest.
    fn to_json(&self) -> serde_json::Value {
        let file =
            |part: &ModelSourcePart| serde_json::json!({ "url": part.url, "sha256": part.sha256 });
        let mut source = serde_json::json!({
            "url": self.url,
            "sha256": self.sha256,
            "digest_source": self.digest_source,
            "licence": self.licence,
        });
        if !self.parts.is_empty() {
            source["parts"] = self.parts.iter().map(file).collect();
        }
        if let Some(drafter) = &self.drafter {
            source["drafter"] = file(drafter);
        }
        if let Some(projector) = &self.projector {
            source["projector"] = file(projector);
        }
        if !self.pieces.is_empty() {
            let piece = |piece: &ModelSourcePiece| {
                serde_json::json!({
                    "url": piece.url,
                    "sha256": piece.sha256,
                    "size": piece.size,
                })
            };
            source["pieces"] = self.pieces.iter().map(piece).collect();
        }
        source
    }
}

/// What `Client::import_drafter` and `Client::import_projector` send: a
/// file for a model the store holds without one (specs/0174, DRM-22;
/// specs/0178, WPM-20).
#[derive(Debug, Clone)]
pub struct CompanionImport {
    /// The digest of the stored bundle that gets the file.
    pub bundle: String,
    pub file: PathBuf,
    /// Where the stored model and the file came from.
    pub source: ModelSource,
}

/// One further file of a pulled model: a split model's part, its drafter or
/// its projector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSourcePart {
    pub url: String,
    pub sha256: String,
}

struct SentFile {
    wire_name: String,
    path: PathBuf,
    size: u64,
}

fn file_size(path: &Path) -> Result<u64, AntinetError> {
    let metadata = std::fs::metadata(path).map_err(|source| AntinetError::File {
        action: "inspect",
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(AntinetError::Request(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    Ok(metadata.len())
}

/// The body's pieces, read on a blocking thread and handed over a bounded
/// channel; a read error or a file that changed size ends the body with an
/// error, so the service sees a cut body and imports nothing.
struct ChannelBody {
    pieces: mpsc::Receiver<Result<Bytes, std::io::Error>>,
}

impl Body for ChannelBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, std::io::Error>>> {
        self.pieces
            .poll_recv(context)
            .map(|piece| piece.map(|result| result.map(Frame::data)))
    }
}

fn send_files(
    description: Bytes,
    files: Vec<SentFile>,
    pieces: &mpsc::Sender<Result<Bytes, std::io::Error>>,
) -> Result<(), (PathBuf, std::io::Error)> {
    if pieces.blocking_send(Ok(description)).is_err() {
        return Ok(());
    }
    for file in files {
        let failed = |error| (file.path.clone(), error);
        let mut reader = std::fs::File::open(&file.path).map_err(failed)?;
        let mut sent: u64 = 0;
        loop {
            let mut piece = vec![0u8; PIECE_BYTES];
            let read = reader.read(&mut piece).map_err(failed)?;
            if read == 0 {
                break;
            }
            piece.truncate(read);
            sent += read as u64;
            if sent > file.size {
                break;
            }
            // The receiver is gone when the connection ended; the request's
            // own error reports why.
            if pieces.blocking_send(Ok(Bytes::from(piece))).is_err() {
                return Ok(());
            }
        }
        if sent != file.size {
            return Err(failed(std::io::Error::other(format!(
                "it changed size while it was sent ({} bytes, then {sent})",
                file.size
            ))));
        }
    }
    Ok(())
}

impl Client {
    /// Signs a model with the site key and imports it; the answer names the
    /// model, version, role and the bundle's digest. Needs a principal
    /// allowed to import bundles.
    pub async fn import_model(
        &mut self,
        import: &ModelImport,
    ) -> Result<serde_json::Value, AntinetError> {
        let model_wire_name = if import.for_board {
            match import
                .model
                .extension()
                .and_then(|extension| extension.to_str())
            {
                Some("tflite") => BOARD_RUNTIME_FILE,
                Some("micro-trees") => BOARD_TREES_FILE,
                _ => {
                    return Err(AntinetError::Request(format!(
                        "{} is not a .tflite or .micro-trees file, which a board runs",
                        import.model.display()
                    )));
                }
            }
        } else {
            MODEL_FILE
        };
        let mut files = vec![SentFile {
            wire_name: model_wire_name.to_string(),
            size: file_size(&import.model)?,
            path: import.model.clone(),
        }];
        if import.for_board && !import.parts.is_empty() {
            return Err(AntinetError::Request(
                "a board model is one file and has no parts".to_string(),
            ));
        }
        for (index, part) in import.parts.iter().enumerate() {
            files.push(SentFile {
                wire_name: format!("model-part-{:05}.gguf", index + 2),
                size: file_size(part)?,
                path: part.clone(),
            });
        }
        match (import.for_board, &import.ports) {
            (true, Some(ports)) => files.push(SentFile {
                wire_name: BOARD_PORTS_FILE.to_string(),
                size: file_size(ports)?,
                path: ports.clone(),
            }),
            (false, None) => {}
            _ => {
                return Err(AntinetError::Request(
                    "a board model is sent with its ports file, and only a board model has one"
                        .to_string(),
                ));
            }
        }
        if let Some(projector) = &import.projector {
            files.push(SentFile {
                wire_name: PROJECTOR_FILE.to_string(),
                size: file_size(projector)?,
                path: projector.clone(),
            });
        }
        if let Some(drafter) = &import.drafter {
            files.push(SentFile {
                wire_name: DRAFTER_FILE.to_string(),
                size: file_size(drafter)?,
                path: drafter.clone(),
            });
        }
        let mut description = serde_json::json!({
            "name": import.name,
            "role": import.role,
            "files": files
                .iter()
                .map(|file| serde_json::json!({ "name": file.wire_name, "size": file.size }))
                .collect::<Vec<_>>(),
        });
        if let Some(version) = import.version {
            description["version"] = serde_json::Value::from(version);
        }
        // Sent only for a board model, so a service from before specs/0133 still takes the rest.
        if import.for_board {
            description["for_board"] = serde_json::Value::Bool(true);
        }
        // Sent only for a pulled or copied model, so a service from before
        // specs/0147 still takes the rest.
        if let Some(source) = &import.source {
            description["source"] = source.to_json();
        }
        self.send_import(IMPORT_PATH, &description, files).await
    }

    /// Adds a drafter to a stored model: the service makes the model's next
    /// version from its own files and this one, and answers as for a whole
    /// model. The version before it stays.
    pub async fn import_drafter(
        &mut self,
        import: &CompanionImport,
    ) -> Result<serde_json::Value, AntinetError> {
        self.import_companion(DRAFTER_IMPORT_PATH, DRAFTER_FILE, import)
            .await
    }

    /// As `import_drafter`, for a projector.
    pub async fn import_projector(
        &mut self,
        import: &CompanionImport,
    ) -> Result<serde_json::Value, AntinetError> {
        self.import_companion(PROJECTOR_IMPORT_PATH, PROJECTOR_FILE, import)
            .await
    }

    /// Asks whether a model would load on this site before its files are
    /// fetched, by the headers of the files (specs/0191, MSR-13).
    pub async fn judge_model(
        &mut self,
        question: &ModelQuestion,
    ) -> Result<serde_json::Value, AntinetError> {
        let described = |header: &FileHeader| {
            serde_json::json!({
                "header_bytes": header.bytes.len(),
                "file_bytes": header.file_bytes,
            })
        };
        let description = serde_json::to_vec(&serde_json::json!({
            "name": question.name,
            "files": question.files.iter().map(described).collect::<Vec<_>>(),
            "drafter": question.drafter.as_ref().map(described),
            "projector": question.projector.as_ref().map(described),
        }))
        .map_err(|error| AntinetError::Request(error.to_string()))?;
        let description_length = description.len().to_string();
        let headers = question
            .files
            .iter()
            .chain(&question.drafter)
            .chain(&question.projector)
            .map(|header| Bytes::from(header.bytes.clone()));
        let pieces: Vec<Bytes> = std::iter::once(Bytes::from(description))
            .chain(headers)
            .collect();
        let (sender, receiver) = mpsc::channel(pieces.len());
        for piece in pieces {
            sender
                .try_send(Ok(piece))
                .map_err(|error| AntinetError::Request(error.to_string()))?;
        }
        drop(sender);
        let body: RequestBody = ChannelBody { pieces: receiver }.boxed_unsync();
        let request = self.build_with_body(
            "POST",
            MODEL_FIT_PATH,
            &[
                ("content-type", "application/octet-stream"),
                (DESCRIPTION_LENGTH_HEADER, &description_length),
            ],
            body,
        )?;
        let answer = self.connection.exchange(request).await;
        read(&answer?, MODEL_FIT_PATH)
    }

    async fn import_companion(
        &mut self,
        path: &'static str,
        wire_name: &str,
        import: &CompanionImport,
    ) -> Result<serde_json::Value, AntinetError> {
        let file = SentFile {
            wire_name: wire_name.to_string(),
            size: file_size(&import.file)?,
            path: import.file.clone(),
        };
        let description = serde_json::json!({
            "bundle": import.bundle,
            "size": file.size,
            "source": import.source.to_json(),
        });
        self.send_import(path, &description, vec![file]).await
    }

    async fn send_import(
        &mut self,
        path: &'static str,
        description: &serde_json::Value,
        files: Vec<SentFile>,
    ) -> Result<serde_json::Value, AntinetError> {
        let description = serde_json::to_vec(description)
            .map_err(|error| AntinetError::Request(error.to_string()))?;
        let description_length = description.len().to_string();
        let (sender, receiver) = mpsc::channel(PIECES_AHEAD);
        let reading = tokio::task::spawn_blocking(move || {
            let outcome = send_files(Bytes::from(description), files, &sender);
            if let Err((_, error)) = &outcome {
                let _ =
                    sender.blocking_send(Err(std::io::Error::new(error.kind(), error.to_string())));
            }
            outcome
        });
        let body: RequestBody = ChannelBody { pieces: receiver }.boxed_unsync();
        let request = self.build_with_body(
            "POST",
            path,
            &[
                ("content-type", "application/octet-stream"),
                (DESCRIPTION_LENGTH_HEADER, &description_length),
            ],
            body,
        )?;
        let answer = self.connection.exchange(request).await;
        // A file that could not be read cuts the body, so its own error is
        // the cause to report rather than the connection's.
        reading
            .await
            .map_err(|error| AntinetError::Request(format!("the file reader failed: {error}")))?
            .map_err(|(path, source)| AntinetError::File {
                action: "read",
                path,
                source,
            })?;
        read(&answer?, path)
    }
}
