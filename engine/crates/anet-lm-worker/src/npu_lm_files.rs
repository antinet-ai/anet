//! Which of a bundle's files the AMD NPU runtime reads (specs/0107 NAB-4): the weights named by the
//! entry (`.q4nx`), which the runtime reads as `model.q4nx`, the model's configuration, its
//! tokenizer, its catalog entry, the NPU kernels it runs (`.xclbin`) and the other files beside
//! them, such as the tokenizer's configuration.

pub const ENTRY_EXTENSION: &str = ".q4nx";
/// The name the runtime reads the weights by.
pub const WEIGHTS: &str = "model.q4nx";
pub const CONFIGURATION: &str = "config.json";
pub const TOKENIZER: &str = "tokenizer.json";
/// The model's entry in the runtime's catalog: its family, size and backend.
pub const CATALOG_ENTRY: &str = "model_info.json";
pub const KERNEL_EXTENSION: &str = ".xclbin";
/// The most a catalog entry may hold; the runtime's whole catalog is about 230 KB.
pub const MAX_CATALOG_ENTRY_BYTES: usize = 64 * 1024;

/// Catalog keys that point the runtime at files outside the model's own folder.
const OUTSIDE_PATH_KEYS: [&str; 3] = ["draft_model_path", "xclbin_folder", "base_model"];

/// Where each handed file goes in the folder the runtime reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    /// In the model's folder, under this name.
    Model(String),
    /// Among the model's kernels, under this name.
    Kernel(String),
}

/// The files of a bundle laid out for the runtime, and its catalog entry's position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selected {
    /// One placement per handed file, in the order of the names.
    pub placements: Vec<Placement>,
    pub catalog_entry: usize,
}

/// The layout of a bundle whose entry is `entry`, or why it cannot be read: a missing file named,
/// or a file name that is not a plain name.
pub fn select(entry: &str, names: &[String]) -> Result<Selected, String> {
    if !entry.ends_with(ENTRY_EXTENSION) || entry.len() == ENTRY_EXTENSION.len() {
        return Err(format!(
            "the entry {entry} is not weights in the AMD NPU format ({ENTRY_EXTENSION})"
        ));
    }
    let mut placements = Vec::with_capacity(names.len());
    for name in names {
        if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\', '\0']) {
            return Err(format!(
                "the bundle names a file {name:?}, which is not a plain file name"
            ));
        }
        let placement = if name == entry {
            Placement::Model(WEIGHTS.to_string())
        } else if name == WEIGHTS {
            return Err(format!(
                "the bundle holds {WEIGHTS} beside its entry {entry}, and the runtime reads the entry by that name"
            ));
        } else if name.ends_with(KERNEL_EXTENSION) {
            Placement::Kernel(name.clone())
        } else {
            Placement::Model(name.clone())
        };
        placements.push(placement);
    }
    let position = |wanted: &str| {
        names
            .iter()
            .position(|name| name == wanted)
            .ok_or_else(|| format!("the bundle holds no {wanted}, which the model needs"))
    };
    position(entry)?;
    position(CONFIGURATION)?;
    position(TOKENIZER)?;
    let catalog_entry = position(CATALOG_ENTRY)?;
    if !placements
        .iter()
        .any(|placement| matches!(placement, Placement::Kernel(_)))
    {
        return Err(format!(
            "the bundle holds no NPU kernels ({KERNEL_EXTENSION}), which the model runs"
        ));
    }
    Ok(Selected {
        placements,
        catalog_entry,
    })
}

/// The catalog entry as the runtime reads it, refused when it names no family or points the
/// runtime at files outside the model's folder.
pub fn catalog_entry(bytes: &[u8]) -> Result<serde_json::Value, String> {
    if bytes.len() > MAX_CATALOG_ENTRY_BYTES {
        return Err(format!(
            "{CATALOG_ENTRY} is {} bytes, above {MAX_CATALOG_ENTRY_BYTES}",
            bytes.len()
        ));
    }
    let entry: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("{CATALOG_ENTRY} is not JSON: {error}"))?;
    let object = entry
        .as_object()
        .ok_or_else(|| format!("{CATALOG_ENTRY} is not a JSON object"))?;
    let family = entry
        .pointer("/details/family")
        .and_then(serde_json::Value::as_str)
        .filter(|family| !family.is_empty());
    if family.is_none() {
        return Err(format!("{CATALOG_ENTRY} names no details.family"));
    }
    if let Some(key) = OUTSIDE_PATH_KEYS
        .iter()
        .find(|key| object.contains_key(**key))
    {
        return Err(format!(
            "{CATALOG_ENTRY} names {key}, which would read files outside the bundle"
        ));
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| name.to_string()).collect()
    }

    fn whole() -> Vec<String> {
        names(&[
            "qwen3-0.6b.q4nx",
            CONFIGURATION,
            TOKENIZER,
            CATALOG_ENTRY,
            "tokenizer_config.json",
            "layer.xclbin",
            "attn.xclbin",
        ])
    }

    #[test]
    fn a_whole_bundle_is_laid_out() {
        let selected = select("qwen3-0.6b.q4nx", &whole()).unwrap();
        assert_eq!(selected.catalog_entry, 3);
        assert_eq!(
            selected.placements[0],
            Placement::Model(WEIGHTS.to_string())
        );
        assert_eq!(
            selected.placements[4],
            Placement::Model("tokenizer_config.json".to_string())
        );
        assert_eq!(
            selected.placements[5],
            Placement::Kernel("layer.xclbin".to_string())
        );
    }

    #[test]
    fn a_missing_file_is_named() {
        for missing in [CONFIGURATION, TOKENIZER, CATALOG_ENTRY] {
            let bundle: Vec<String> = whole().into_iter().filter(|name| name != missing).collect();
            let error = select("qwen3-0.6b.q4nx", &bundle).unwrap_err();
            assert!(error.contains(missing), "{error}");
        }
        let without_kernels: Vec<String> = whole()
            .into_iter()
            .filter(|name| !name.ends_with(KERNEL_EXTENSION))
            .collect();
        let error = select("qwen3-0.6b.q4nx", &without_kernels).unwrap_err();
        assert!(error.contains("kernels"), "{error}");
        let error = select("qwen3.xml", &whole()).unwrap_err();
        assert!(error.contains(ENTRY_EXTENSION), "{error}");
    }

    #[test]
    fn names_that_are_not_plain_are_refused() {
        for bad in ["../config.json", ".hidden", "a/b", ""] {
            let mut bundle = whole();
            bundle.push(bad.to_string());
            assert!(select("qwen3-0.6b.q4nx", &bundle).is_err(), "{bad:?}");
        }
        let mut bundle = whole();
        bundle.push(WEIGHTS.to_string());
        assert!(
            select("qwen3-0.6b.q4nx", &bundle)
                .unwrap_err()
                .contains(WEIGHTS)
        );
    }

    #[test]
    fn a_catalog_entry_must_name_a_family_and_stay_inside() {
        let entry = catalog_entry(br#"{"details":{"family":"qwen3"},"size":600000000}"#).unwrap();
        assert_eq!(entry["details"]["family"], "qwen3");
        assert!(
            catalog_entry(br#"{"details":{}}"#)
                .unwrap_err()
                .contains("family")
        );
        assert!(catalog_entry(b"[]").is_err());
        let outside = catalog_entry(br#"{"details":{"family":"qwen3"},"xclbin_folder":"x"}"#);
        assert!(outside.unwrap_err().contains("xclbin_folder"));
        let too_big = vec![b' '; MAX_CATALOG_ENTRY_BYTES + 1];
        assert!(catalog_entry(&too_big).is_err());
    }
}
