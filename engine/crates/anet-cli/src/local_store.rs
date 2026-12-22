//! The model store another local engine keeps on this machine, read so
//! `anet import --from-ollama` can copy its models without downloading them
//! again (specs/0147, TWI-11). Each manifest names its model file by the
//! file's SHA-256; that digest is what the service checks the copy against.

use crate::{CliError, io_error};
use serde::Deserialize;
use std::path::{Path, PathBuf};

const MODEL_LAYER: &str = "application/vnd.ollama.image.model";
const PROJECTOR_LAYER: &str = "application/vnd.ollama.image.projector";
const MANIFEST_FOLDERS: [&str; 2] = ["manifests-v2", "manifests"];
const MAX_MANIFEST_BYTES: u64 = 1 << 20;

#[derive(Debug)]
pub struct LocalModel {
    /// The name in this store: `model` for the default namespace and the
    /// `latest` tag, else with `namespace-` before and `-tag` after.
    pub name: String,
    pub manifest: PathBuf,
    pub blob: PathBuf,
    pub sha256: String,
    pub size: u64,
    pub projector: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Layer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    size: u64,
}

/// Every single-file model the store at `root` holds; a manifest that
/// lists other manifests, or holds no GGUF model layer, is passed over by
/// name on standard error.
pub fn models(root: &Path) -> Result<Vec<LocalModel>, CliError> {
    let mut found = Vec::new();
    for folder in MANIFEST_FOLDERS {
        let manifests = root.join(folder);
        if std::fs::symlink_metadata(&manifests).is_err() {
            continue;
        }
        for manifest in manifest_files(&manifests)? {
            let relative = manifest.strip_prefix(&manifests).map_err(|_| {
                CliError::Failed(format!("{} is outside its store", manifest.display()))
            })?;
            let parts: Vec<String> = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect();
            let [_host, namespace, model, tag] = parts.as_slice() else {
                continue;
            };
            let name = local_name(namespace, model, tag);
            if found
                .iter()
                .any(|existing: &LocalModel| existing.name == name)
            {
                continue;
            }
            match read_model(root, &manifest, name.clone())? {
                Some(model) => found.push(model),
                None => eprintln!("anet: {name} is not a single GGUF model file; passed over"),
            }
        }
    }
    Ok(found)
}

fn local_name(namespace: &str, model: &str, tag: &str) -> String {
    let base = if namespace == "library" {
        model.to_string()
    } else {
        format!("{namespace}-{model}")
    };
    if tag == "latest" {
        base
    } else {
        format!("{base}-{tag}")
    }
}

fn manifest_files(folder: &Path) -> Result<Vec<PathBuf>, CliError> {
    let mut files = Vec::new();
    let mut pending = vec![folder.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).map_err(io_error("list", &directory))? {
            let entry = entry.map_err(io_error("list", &directory))?;
            let kind = entry
                .file_type()
                .map_err(io_error("inspect", &entry.path()))?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                files.push(entry.path());
            }
        }
    }
    files.sort();
    Ok(files)
}

fn read_model(root: &Path, manifest: &Path, name: String) -> Result<Option<LocalModel>, CliError> {
    let size = std::fs::metadata(manifest)
        .map_err(io_error("inspect", manifest))?
        .len();
    if size > MAX_MANIFEST_BYTES {
        return Ok(None);
    }
    let bytes = std::fs::read(manifest).map_err(io_error("read", manifest))?;
    let Ok(parsed) = serde_json::from_slice::<Manifest>(&bytes) else {
        return Ok(None);
    };
    let models: Vec<&Layer> = parsed
        .layers
        .iter()
        .filter(|layer| layer.media_type == MODEL_LAYER)
        .collect();
    let [model] = models.as_slice() else {
        return Ok(None);
    };
    let Some(sha256) = blob_digest(&model.digest) else {
        return Ok(None);
    };
    let blob = root.join("blobs").join(format!("sha256-{sha256}"));
    let projector = match parsed
        .layers
        .iter()
        .find(|layer| layer.media_type == PROJECTOR_LAYER)
    {
        Some(layer) => match blob_digest(&layer.digest) {
            Some(digest) => Some(root.join("blobs").join(format!("sha256-{digest}"))),
            None => return Ok(None),
        },
        None => None,
    };
    Ok(Some(LocalModel {
        name,
        manifest: manifest.to_path_buf(),
        blob,
        sha256,
        size: model.size,
        projector,
    }))
}

/// The hex of a `sha256:<64 hex>` digest, which also names its blob file.
fn blob_digest(digest: &str) -> Option<String> {
    let hex = digest.strip_prefix("sha256:")?;
    (hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then(|| hex.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_local_api_mapping() {
        assert_eq!(local_name("library", "qwen3", "4b"), "qwen3-4b");
        assert_eq!(local_name("library", "qwen3", "latest"), "qwen3");
        assert_eq!(local_name("someone", "tuned", "q8"), "someone-tuned-q8");
    }

    #[test]
    fn a_store_is_read_from_its_manifests() {
        let root = tempfile::tempdir().unwrap();
        let digest = "a".repeat(64);
        let manifest = root
            .path()
            .join("manifests/registry.ollama.ai/library/qwen3/4b");
        std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        std::fs::write(
            &manifest,
            format!(
                r#"{{"schemaVersion":2,"layers":[{{"mediaType":"{MODEL_LAYER}","digest":"sha256:{digest}","size":12}},
                {{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:{digest}","size":3}}]}}"#
            ),
        )
        .unwrap();
        let list = root
            .path()
            .join("manifests/registry.ollama.ai/library/mixed/latest");
        std::fs::create_dir_all(list.parent().unwrap()).unwrap();
        std::fs::write(&list, r#"{"schemaVersion":2,"manifests":[]}"#).unwrap();
        let found = models(root.path()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "qwen3-4b");
        assert_eq!(found[0].sha256, digest);
        assert!(found[0].blob.ends_with(format!("blobs/sha256-{digest}")));
        assert!(found[0].projector.is_none());
    }
}
