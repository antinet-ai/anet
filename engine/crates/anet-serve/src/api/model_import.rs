//! `POST /v1/models/import` (specs/0067, TMF-3 to TMF-8): a language or
//! embedding model, and its projector, arrive over the connection after a
//! JSON description; the service stages them privately, signs the bundle
//! with the site key and imports it. No path a caller names is read.

use super::body::{CutFile, read_import_description, stage_files, stage_files_cut};
use super::pull_check::{self, Companion};
use super::types::{ImportResponse, ModelImportDescription};
use super::{AppState, import_role, validate_model_name};
use crate::board::ports::{PORTS_FILE, parse_ports};
use crate::errors::ServeError;
use crate::fit::{Companions, LoadSettings};
use crate::peer::ConnectionInfo;
use anet_trust::BundleKind;
use anet_trust::micro_model::MICRO_DEVICE_SIGNATURE_FILE;
use anet_trust::sign::{
    BundleSpec, sign_bundle_directory_with_digests, sign_split_bundle_directory_with_digests,
};
use anet_trust::{DRAFTER_FILE_NAME, PROJECTOR_FILE_NAME};
use anet_trust::{FileEntry, ModelRole, SignerKeyPair};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use std::sync::Arc;

/// The header giving the length of the import description at the start of
/// the body.
pub const MODEL_IMPORT_HEADER_BYTES: &str = "x-anet-model-header-bytes";
/// The name the description gives the model file.
pub const MODEL_IMPORT_FILE: &str = "model.gguf";

/// The part number of a split model's further part as the description
/// names it, `model-part-00002.gguf` onwards (specs/0154, SPL-8);
/// `None` for any other name.
fn import_part_number(name: &str) -> Option<usize> {
    let digits = name.strip_prefix("model-part-")?.strip_suffix(".gguf")?;
    if digits.len() != 5 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The name a split model's part `part` (from 2) is stored under beside
/// the entry `<name>.gguf`.
fn stored_part_name(name: &str, part: usize) -> String {
    format!("{name}-part-{part:05}.gguf")
}

/// Whether `staged` is a further part stored beside the entry `entry`.
fn is_stored_part(staged: &str, entry: &str) -> bool {
    let Some(stem) = entry.strip_suffix(".gguf") else {
        return false;
    };
    staged
        .strip_prefix(stem)
        .and_then(|rest| rest.strip_prefix("-part-"))
        .and_then(|rest| rest.strip_suffix(".gguf"))
        .is_some_and(|digits| digits.len() == 5 && digits.bytes().all(|byte| byte.is_ascii_digit()))
}

/// What arrived beside the model's own files, as a load counts it.
fn staged_companions(
    staging: &std::path::Path,
    staged: &[FileEntry],
) -> Result<Companions, ServeError> {
    let projector_tensor_bytes = staged
        .iter()
        .any(|file| file.name == PROJECTOR_FILE_NAME)
        .then(|| crate::engine::tensor_bytes_of(&staging.join(PROJECTOR_FILE_NAME)))
        .transpose()
        .map_err(|error| refused(format!("{PROJECTOR_FILE_NAME} cannot be read: {error}")))?;
    Ok(Companions {
        projector_tensor_bytes,
    })
}

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

/// The files to stage, in the order their bytes arrive, under the names the
/// bundle uses: `<name>.gguf` for the model, `mmproj.gguf` for a
/// projector (TMF-5) and `draft.gguf` for a chat model's drafter (BDS-3).
/// The name the model file is stored under: a board model is no GGUF file (specs/0073, DGW-1).
fn entry_name(name: &str, role: &ModelRole) -> String {
    if role.is_micro_chat() {
        format!("{name}.bin")
    } else {
        format!("{name}.gguf")
    }
}

/// The largest ports file a board model's import takes.
const BOARD_PORTS_MAX_BYTES: u64 = 64 * 1024;

/// The role a board model is imported under (specs/0133 BDG-12): the task's, which names no
/// language model, runtime or chat board model.
fn board_role(role: Option<&str>) -> Result<ModelRole, ServeError> {
    let name = role.ok_or_else(|| refused("a board model is imported under its task's role"))?;
    let role = ModelRole::new(name).map_err(|error| refused(error.to_string()))?;
    if role.is_language_model()
        || role.is_inference_runtime()
        || role.is_micro_chat()
        || role.is_transcription()
    {
        return Err(refused(format!(
            "{name:?} is not a task's role; a board model is a task's decision model"
        )));
    }
    Ok(role)
}

/// A board model's files: `model.tflite` or `model.micro-trees` and `ports.json`, staged as
/// `<name>.tflite` or `<name>.micro-trees` and `ports.json`. The entry comes first.
fn board_staged_files(
    description: &ModelImportDescription,
    max_total_bytes: u64,
) -> Result<Vec<(String, u64)>, ServeError> {
    let mut entry: Option<(String, u64)> = None;
    let mut ports: Option<(String, u64)> = None;
    for file in &description.files {
        if file.size == 0 {
            return Err(refused(format!("{:?} is empty", file.name)));
        }
        let extension = match file.name.as_str() {
            "model.tflite" => "tflite",
            "model.micro-trees" => "micro-trees",
            PORTS_FILE => {
                if ports.is_some() {
                    return Err(refused(format!("{PORTS_FILE:?} is sent twice")));
                }
                if file.size > BOARD_PORTS_MAX_BYTES {
                    return Err(refused(format!(
                        "{PORTS_FILE} holds {} bytes; it may hold {BOARD_PORTS_MAX_BYTES}",
                        file.size
                    )));
                }
                ports = Some((PORTS_FILE.to_string(), file.size));
                continue;
            }
            other => {
                return Err(refused(format!(
                    "{other:?} is not a file a board model's import takes; it takes model.tflite or model.micro-trees, and {PORTS_FILE}"
                )));
            }
        };
        if entry.is_some() {
            return Err(refused("a board model is one model file"));
        }
        entry = Some((format!("{}.{extension}", description.name), file.size));
    }
    let entry =
        entry.ok_or_else(|| refused("the import holds no model.tflite or model.micro-trees"))?;
    let ports =
        ports.ok_or_else(|| refused(format!("a board model's import holds {PORTS_FILE}")))?;
    let total = entry.1.saturating_add(ports.1);
    if total > max_total_bytes {
        return Err(refused(format!(
            "the files hold {total} bytes; the site allows {max_total_bytes} (model_max_import_bytes)"
        )));
    }
    Ok(vec![entry, ports])
}

fn staged_files(
    description: &ModelImportDescription,
    role: &ModelRole,
    max_total_bytes: u64,
) -> Result<Vec<(String, u64)>, ServeError> {
    if description.for_board {
        return board_staged_files(description, max_total_bytes);
    }
    let mut model_seen = false;
    let mut projector_seen = false;
    let mut drafter_seen = false;
    let mut next_part = 2usize;
    let mut total: u64 = 0;
    let mut staged = Vec::with_capacity(description.files.len());
    for file in &description.files {
        let staged_name = if let Some(part) = import_part_number(&file.name) {
            if role.is_micro_chat() {
                return Err(refused("a board model is one file and takes no parts"));
            }
            if !model_seen {
                return Err(refused(format!(
                    "{:?} comes before {MODEL_IMPORT_FILE}, the model's first part",
                    file.name
                )));
            }
            if part != next_part {
                return Err(refused(format!(
                    "{:?} is out of order: part {next_part} comes next",
                    file.name
                )));
            }
            if part > anet_trust::MAX_MODEL_PARTS {
                return Err(refused(format!(
                    "a split model has at most {} parts",
                    anet_trust::MAX_MODEL_PARTS
                )));
            }
            next_part += 1;
            stored_part_name(&description.name, part)
        } else {
            match file.name.as_str() {
                MODEL_IMPORT_FILE if !model_seen => {
                    model_seen = true;
                    entry_name(&description.name, role)
                }
                PROJECTOR_FILE_NAME if role.is_micro_chat() => {
                    return Err(refused("a board model takes no projector"));
                }
                PROJECTOR_FILE_NAME if !projector_seen => {
                    projector_seen = true;
                    PROJECTOR_FILE_NAME.to_string()
                }
                DRAFTER_FILE_NAME if !role.is_explanation() => {
                    return Err(refused(format!(
                        "a {role} model takes no drafter; only an explanation model drafts"
                    )));
                }
                DRAFTER_FILE_NAME if !drafter_seen => {
                    drafter_seen = true;
                    DRAFTER_FILE_NAME.to_string()
                }
                MODEL_IMPORT_FILE | PROJECTOR_FILE_NAME | DRAFTER_FILE_NAME => {
                    return Err(refused(format!("{:?} is sent twice", file.name)));
                }
                other => {
                    return Err(refused(format!(
                        "{other:?} is not a file the import takes; it takes {MODEL_IMPORT_FILE}, a split model's further parts as model-part-00002.gguf onwards, {PROJECTOR_FILE_NAME} and {DRAFTER_FILE_NAME}"
                    )));
                }
            }
        };
        if file.size == 0 {
            return Err(refused(format!("{:?} is empty", file.name)));
        }
        total = total
            .checked_add(file.size)
            .ok_or_else(|| refused("the files' sizes overflow"))?;
        staged.push((staged_name, file.size));
    }
    if !model_seen {
        return Err(refused(format!("the import holds no {MODEL_IMPORT_FILE}")));
    }
    if total > max_total_bytes {
        return Err(refused(format!(
            "the files hold {total} bytes; the site allows {max_total_bytes} (model_max_import_bytes)"
        )));
    }
    Ok(staged)
}

/// The description's checks, for the request-body fuzz target
/// (specs/0067, TMF-13).
/// The board's signature of the model (specs/0105's device signature), made here while the importer
/// holds the site key and kept beside the model, so an upload later needs no key (DGW-1, DGW-5).
fn write_device_signature(
    staging: &std::path::Path,
    entry: &str,
    signer: &SignerKeyPair,
) -> Result<(), ServeError> {
    let model_path = staging.join(entry);
    let model = std::fs::read(&model_path).map_err(ServeError::io("read", &model_path))?;
    let signature_path = staging.join(MICRO_DEVICE_SIGNATURE_FILE);
    std::fs::write(&signature_path, signer.sign_micro_model(&model))
        .map_err(ServeError::io("write", &signature_path))
}

#[cfg(fuzzing)]
pub(super) fn fuzz_description(body: &[u8], max_total_bytes: u64) {
    if let Ok(description) = serde_json::from_slice::<ModelImportDescription>(body) {
        let _ = validate_model_name(&description.name);
        let role = if description.for_board {
            board_role(description.role.as_deref())
        } else {
            import_role(description.role.as_deref())
        };
        if let Ok(role) = role {
            let _ = staged_files(&description, &role, max_total_bytes);
        }
        if let Some(source) = &description.source {
            pull_check::fuzz_source(
                source,
                description.files.first().map_or(0, |file| file.size),
            );
        }
    }
}

pub(super) async fn import(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<ImportResponse>, super::ApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    // Unsealing the site signing key is the import's authorisation
    // (ImportBundle on Engine), so it runs before any byte of a file is read.
    let signer = state
        .access
        .site_signing_key_pair(&session)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let import_hold = state.hold_model_import()?;
    let settings = state.settings();
    let (description, mut reader): (ModelImportDescription, _) = read_import_description(
        &headers,
        MODEL_IMPORT_HEADER_BYTES,
        body,
        ServeError::ModelImportRefused,
    )
    .await?;
    validate_model_name(&description.name)?;
    let role = if description.for_board {
        board_role(description.role.as_deref())?
    } else {
        import_role(description.role.as_deref())?
    };
    let source = description.source.clone();
    if let Some(source) = &source
        && let Err(error) = pull_check::check_allowed(source, &settings)
    {
        record_pull(&state, &session, source, &description.name, Err(&error))?;
        return Err(error.into());
    }
    let files = staged_files(&description, &role, settings.model_max_import_bytes)?;
    let for_board = description.for_board;
    // The entry is the first staged file of a board model, and named by role otherwise.
    let entry = if for_board {
        files[0].0.clone()
    } else {
        entry_name(&description.name, &role)
    };
    let staging = crate::service::StagingDirectory::create(&state.import_directory)?;
    // A model whose request names no role takes the one its header shows (TWI-11, RRK-1).
    let role_from_header = description.role.is_none() && !for_board;
    let requested_version = description.version;
    let outcome = async {
        let staged_entries = match &source {
            Some(source) if !source.pieces.is_empty() => {
                let model_bytes = files
                    .iter()
                    .find(|(name, _)| *name == entry)
                    .map_or(0, |(_, size)| *size);
                let cut = CutFile {
                    name: &entry,
                    piece_sizes: &pull_check::piece_sizes(source, model_bytes)?,
                };
                let (staged, pieces) =
                    stage_files_cut(&mut reader, staging.path(), &files, cut).await?;
                pull_check::check_pieces(&pieces, source)?;
                staged
            }
            _ => stage_files(&mut reader, staging.path(), &files).await?,
        };
        let staged_directory = staging.path().to_path_buf();
        let session_for_import = session.clone();
        let pulled = source.clone();
        let check_settings = LoadSettings::of(
            &settings.clone().for_model(&description.name),
            state.engine.weight_reading(),
        );
        let budget_bytes = state.budget.memory_bytes();
        let store = Arc::clone(&state.store);
        let role = role.clone();
        super::import_blocking(Some(import_hold), move || {
            let mut role = role;
            // The model's weight files in order: the entry, then a split
            // model's further parts as they arrived (specs/0154, SPL-7).
            let part_names = std::iter::once(entry.clone())
                .chain(
                    staged_entries
                        .iter()
                        .filter(|staged| is_stored_part(&staged.name, &entry))
                        .map(|staged| staged.name.clone()),
                )
                .collect::<Vec<_>>();
            let staged_part = |name: &String| {
                staged_entries
                    .iter()
                    .find(|staged| staged.name == *name)
                    .map(|staged| (staged_directory.join(name), staged.sha256))
                    .ok_or_else(|| refused(format!("{name} was not staged")))
            };
            let staged_parts = part_names
                .iter()
                .map(staged_part)
                .collect::<Result<Vec<_>, _>>()?;
            let staged_paths = staged_parts
                .iter()
                .map(|(path, _)| path.as_path())
                .collect::<Vec<_>>();
            if let Some(pulled) = &pulled {
                for companion in [Companion::Drafter, Companion::Projector] {
                    pull_check::check_pulled_companion(companion, pulled, &staged_entries)?;
                }
                let checked = staged_parts
                    .iter()
                    .map(|(path, sha256)| (path.as_path(), *sha256))
                    .collect::<Vec<_>>();
                let header_role = pull_check::check_staged(
                    &checked,
                    pulled,
                    staged_companions(&staged_directory, &staged_entries)?,
                    &check_settings,
                    budget_bytes,
                )?;
                if role_from_header {
                    role = header_role;
                }
            } else if !role.is_micro_chat() && !for_board {
                // Every GGUF model's files are read before they are signed,
                // so a split model missing a part, or a part from another
                // model, never enters the store (SPL-7).
                let header = super::model_kind::read_model_header(&staged_paths)?;
                if role_from_header {
                    role = super::model_kind::role_of_header(&header)?;
                }
            }
            // A role named by the request gets the same head check the
            // header's own role gets (RRK-2).
            if role.is_reranking() && !role_from_header {
                super::model_kind::check_reranker_header(&super::model_kind::read_model_header(
                    &staged_paths,
                )?)?;
            }
            if staged_entries
                .iter()
                .any(|file| file.name == DRAFTER_FILE_NAME)
            {
                super::model_kind::check_drafter(
                    &super::model_kind::read_model_header(&staged_paths)?,
                    &staged_directory.join(DRAFTER_FILE_NAME),
                )?;
            }
            let projector = staged_directory.join(PROJECTOR_FILE_NAME);
            if staged_entries
                .iter()
                .any(|file| file.name == PROJECTOR_FILE_NAME)
            {
                super::model_kind::check_projector(&projector)?;
            }
            if for_board {
                let ports_path = staged_directory.join(PORTS_FILE);
                let ports =
                    std::fs::read(&ports_path).map_err(ServeError::io("read", &ports_path))?;
                parse_ports(&ports)?;
            }
            // Without a version the store's next free one for this role and the site key is
            // taken; the import hold keeps every other import out until this one is in.
            let version = match requested_version {
                Some(version) => version,
                None => store.next_version(
                    &session_for_import,
                    &role,
                    BundleKind::Base,
                    &signer.public_keys()?.key_ids(),
                )?,
            };
            let spec = BundleSpec {
                role,
                kind: BundleKind::Base,
                version,
                base_bundle: None,
                entry,
            };
            if spec.role.is_micro_chat() || for_board {
                write_device_signature(&staged_directory, &spec.entry, &signer)?;
            }
            if part_names.len() > 1 {
                sign_split_bundle_directory_with_digests(
                    &staged_directory,
                    &spec,
                    &part_names,
                    &signer,
                    &staged_entries,
                )?;
            } else {
                sign_bundle_directory_with_digests(
                    &staged_directory,
                    &spec,
                    &signer,
                    &staged_entries,
                )?;
            }
            let digest = store.import(&session_for_import, &staged_directory)?;
            Ok::<_, ServeError>((digest, spec.role, version))
        })
        .await?
    }
    .await;
    let removed = staging.remove();
    if let Some(source) = &source {
        record_pull(
            &state,
            &session,
            source,
            &description.name,
            outcome.as_ref().map(|(digest, _, _)| digest.to_string()),
        )?;
    }
    let (digest, role, version) = outcome.map_err(|error| state.settle(&connection, error))?;
    removed?;
    crate::service::measure_in_background(Arc::clone(&state.engine));
    Ok(Json(ImportResponse {
        name: description.name,
        version,
        role: role.to_string(),
        digest: digest.to_string(),
    }))
}

/// Every pull is logged with where it came from, its digest and whether
/// it entered the store (TWI-6).
pub(super) fn record_pull(
    state: &AppState,
    session: &anet_trust::Session,
    source: &pull_check::PullSource,
    name: &str,
    outcome: Result<String, &ServeError>,
) -> Result<(), ServeError> {
    use anet_trust::security_log::{SecurityEvent, SecurityEventKind};
    let event = match &outcome {
        Ok(_) => SecurityEvent::new(SecurityEventKind::ModelPulled, "anet-serve"),
        Err(_) => SecurityEvent::new(SecurityEventKind::ModelPullRefused, "anet-serve"),
    }
    .field("principal", state.access.pseudonym(session.principal())?)
    .field("model", name)
    .field("url", source.url.as_str())
    .field("sha256", source.sha256.as_str())
    .field("digest_source", source.digest_source.as_str());
    let event = match &source.drafter {
        Some(drafter) => event
            .field("drafter_url", drafter.url.as_str())
            .field("drafter_sha256", drafter.sha256.as_str()),
        None => event,
    };
    let event = match &source.projector {
        Some(projector) => event
            .field("projector_url", projector.url.as_str())
            .field("projector_sha256", projector.sha256.as_str()),
        None => event,
    };
    let event = if source.pieces.is_empty() {
        event
    } else {
        let pieces: Vec<String> = source
            .pieces
            .iter()
            .map(|piece| format!("{} {} {}", piece.sha256, piece.size, piece.url))
            .collect();
        event.field("joined_by_the_pull_from", pieces.join("\n"))
    };
    let event = match outcome {
        Ok(bundle) => event.field("bundle", bundle),
        Err(error) => event.display_field("error", error),
    };
    state.log.record(event)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ModelImportFile;

    fn description(files: &[(&str, u64)]) -> ModelImportDescription {
        ModelImportDescription {
            name: "site-model".to_string(),
            version: Some(1),
            role: None,
            for_board: false,
            source: None,
            files: files
                .iter()
                .map(|(name, size)| ModelImportFile {
                    name: name.to_string(),
                    size: *size,
                })
                .collect(),
        }
    }

    #[test]
    fn the_model_and_projector_are_staged_under_the_bundle_names() {
        let staged = staged_files(
            &description(&[("model.gguf", 10), ("mmproj.gguf", 5)]),
            &ModelRole::explanation(),
            100,
        )
        .unwrap();
        assert_eq!(
            staged,
            vec![
                ("site-model.gguf".to_string(), 10),
                ("mmproj.gguf".to_string(), 5)
            ]
        );
    }

    #[test]
    fn a_chat_model_takes_one_drafter_under_its_bundle_name() {
        let staged = staged_files(
            &description(&[("model.gguf", 10), ("mmproj.gguf", 5), ("draft.gguf", 3)]),
            &ModelRole::explanation(),
            100,
        )
        .unwrap();
        assert_eq!(
            staged,
            vec![
                ("site-model.gguf".to_string(), 10),
                ("mmproj.gguf".to_string(), 5),
                ("draft.gguf".to_string(), 3)
            ]
        );
        let twice = staged_files(
            &description(&[("model.gguf", 10), ("draft.gguf", 3), ("draft.gguf", 3)]),
            &ModelRole::explanation(),
            100,
        )
        .unwrap_err()
        .to_string();
        assert!(twice.contains("sent twice"), "{twice}");
        let embedding = staged_files(
            &description(&[("model.gguf", 10), ("draft.gguf", 3)]),
            &ModelRole::embedding(),
            100,
        )
        .unwrap_err()
        .to_string();
        assert!(embedding.contains("takes no drafter"), "{embedding}");
    }

    /// specs/0154, SPL-8: a split model's parts follow its first part in
    /// order, are stored beside the entry, and are refused out of order,
    /// before the first part, on a board model or past the limit.
    #[test]
    fn a_split_models_parts_are_staged_in_order_beside_the_entry() {
        let staged = staged_files(
            &description(&[
                ("model.gguf", 10),
                ("model-part-00002.gguf", 4),
                ("model-part-00003.gguf", 4),
                ("mmproj.gguf", 5),
            ]),
            &ModelRole::explanation(),
            100,
        )
        .unwrap();
        assert_eq!(
            staged,
            vec![
                ("site-model.gguf".to_string(), 10),
                ("site-model-part-00002.gguf".to_string(), 4),
                ("site-model-part-00003.gguf".to_string(), 4),
                ("mmproj.gguf".to_string(), 5)
            ]
        );
        assert!(is_stored_part(
            "site-model-part-00003.gguf",
            "site-model.gguf"
        ));
        assert!(!is_stored_part("mmproj.gguf", "site-model.gguf"));
        assert!(!is_stored_part("other-part-00002.gguf", "site-model.gguf"));

        let refusal = |files: &[(&str, u64)], role: &ModelRole| {
            staged_files(&description(files), role, u64::MAX)
                .unwrap_err()
                .to_string()
        };
        let skipped = refusal(
            &[("model.gguf", 1), ("model-part-00003.gguf", 1)],
            &ModelRole::explanation(),
        );
        assert!(skipped.contains("out of order"), "{skipped}");
        let first = refusal(
            &[("model-part-00002.gguf", 1), ("model.gguf", 1)],
            &ModelRole::explanation(),
        );
        assert!(first.contains("comes before"), "{first}");
        let board = refusal(
            &[("model.gguf", 1), ("model-part-00002.gguf", 1)],
            &ModelRole::micro_chat(),
        );
        assert!(board.contains("takes no parts"), "{board}");
        let mut too_many = vec![("model.gguf".to_string(), 1)];
        for part in 2..=anet_trust::MAX_MODEL_PARTS + 1 {
            too_many.push((format!("model-part-{part:05}.gguf"), 1));
        }
        let too_many = too_many
            .iter()
            .map(|(name, size)| (name.as_str(), *size))
            .collect::<Vec<_>>();
        let over = refusal(&too_many, &ModelRole::explanation());
        assert!(over.contains("at most 64 parts"), "{over}");
        let bad_name = refusal(
            &[("model.gguf", 1), ("model-part-2.gguf", 1)],
            &ModelRole::explanation(),
        );
        assert!(
            bad_name.contains("not a file the import takes"),
            "{bad_name}"
        );
    }

    fn board_description(files: &[(&str, u64)]) -> ModelImportDescription {
        ModelImportDescription {
            for_board: true,
            role: Some("sensor-patterns".to_string()),
            ..description(files)
        }
    }

    #[test]
    fn a_board_model_is_staged_entry_first_under_its_format() {
        let staged = staged_files(
            &board_description(&[("ports.json", 200), ("model.tflite", 40)]),
            &board_role(Some("sensor-patterns")).unwrap(),
            1000,
        )
        .unwrap();
        assert_eq!(
            staged,
            vec![
                ("site-model.tflite".to_string(), 40),
                ("ports.json".to_string(), 200)
            ]
        );
        let trees = staged_files(
            &board_description(&[("model.micro-trees", 40), ("ports.json", 20)]),
            &board_role(Some("sensor-patterns")).unwrap(),
            1000,
        )
        .unwrap();
        assert_eq!(trees[0].0, "site-model.micro-trees");
    }

    #[test]
    fn bad_board_imports_are_refused() {
        let role = board_role(Some("sensor-patterns")).unwrap();
        let refusal = |files: &[(&str, u64)]| {
            staged_files(&board_description(files), &role, 1000)
                .unwrap_err()
                .to_string()
        };
        assert!(refusal(&[("model.gguf", 10), ("ports.json", 10)]).contains("not a file"));
        assert!(refusal(&[("model.tflite", 10)]).contains("holds ports.json"));
        assert!(refusal(&[("ports.json", 10)]).contains("no model.tflite"));
        assert!(
            refusal(&[
                ("model.tflite", 10),
                ("model.micro-trees", 10),
                ("ports.json", 1)
            ])
            .contains("one model file")
        );
        assert!(refusal(&[("model.tflite", 10), ("ports.json", 70_000)]).contains("may hold"));
        assert!(refusal(&[("model.tflite", 990), ("ports.json", 20)]).contains("allows 1000"));
        for language_role in [
            None,
            Some("explanation"),
            Some("micro-chat"),
            Some("inference-runtime"),
        ] {
            assert!(board_role(language_role).is_err());
        }
    }

    #[test]
    fn bad_descriptions_are_refused() {
        let refusal = |files: &[(&str, u64)], limit: u64| {
            staged_files(&description(files), &ModelRole::explanation(), limit)
                .unwrap_err()
                .to_string()
        };
        assert!(refusal(&[("mmproj.gguf", 1)], 100).contains("holds no model.gguf"));
        assert!(refusal(&[("model.gguf", 1), ("model.gguf", 1)], 100).contains("sent twice"));
        assert!(refusal(&[("../model.gguf", 1)], 100).contains("not a file the import takes"));
        assert!(refusal(&[("model.gguf", 0)], 100).contains("is empty"));
        assert!(refusal(&[("model.gguf", 60), ("mmproj.gguf", 41)], 100).contains("allows 100"));
        assert!(refusal(&[("model.gguf", u64::MAX), ("mmproj.gguf", 1)], 100).contains("overflow"));
    }

    #[test]
    fn a_description_with_a_path_is_refused() {
        for text in [
            r#"{"path":"/etc/shadow","name":"m","version":1,"files":[]}"#,
            r#"{"name":"m","version":1,"projector_path":"/x","files":[]}"#,
        ] {
            assert!(
                serde_json::from_str::<ModelImportDescription>(text).is_err(),
                "{text}"
            );
        }
    }

    #[test]
    fn a_board_model_is_staged_as_bin_and_takes_no_projector() {
        let role = ModelRole::micro_chat();
        assert_eq!(
            staged_files(&description(&[("model.gguf", 10)]), &role, 100).unwrap(),
            vec![("site-model.bin".to_string(), 10)]
        );
        assert!(matches!(
            staged_files(
                &description(&[("model.gguf", 10), ("mmproj.gguf", 5)]),
                &role,
                100
            ),
            Err(ServeError::ModelImportRefused(_))
        ));
        assert!(matches!(
            staged_files(
                &description(&[("model.gguf", 10), ("draft.gguf", 5)]),
                &role,
                100
            ),
            Err(ServeError::ModelImportRefused(_))
        ));
    }

    #[test]
    fn a_task_board_model_takes_no_drafter() {
        let refusal = staged_files(
            &board_description(&[("model.tflite", 10), ("ports.json", 10), ("draft.gguf", 5)]),
            &board_role(Some("sensor-patterns")).unwrap(),
            1000,
        )
        .unwrap_err()
        .to_string();
        assert!(
            refusal.contains("not a file a board model's import takes"),
            "{refusal}"
        );
    }
}
