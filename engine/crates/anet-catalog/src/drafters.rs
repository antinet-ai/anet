//! The drafters a catalog entry names (specs/0174, DRM-19).

use crate::{CatalogEntry, check_pinned_file};
use anet_gguf::split::split_part_name;
use serde::{Deserialize, Serialize};

/// What a model runs on. A drafter helps on some of these and slows the
/// answers down on others, so each is measured apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MachineKind {
    #[serde(rename = "x86-64-cpu")]
    X86_64Cpu,
    #[serde(rename = "arm64-cpu")]
    Arm64Cpu,
    Cuda,
    Vulkan,
    Metal,
}

/// A small model that drafts for the entry's model, on the machines where
/// the two were measured to answer faster together.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogDrafter {
    pub repository: String,
    pub revision: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    pub licence: String,
    pub machines: Vec<MachineKind>,
}

impl CatalogEntry {
    pub fn drafter_for(&self, machine: MachineKind) -> Option<&CatalogDrafter> {
        self.drafters
            .iter()
            .find(|drafter| drafter.machines.contains(&machine))
    }
}

pub(crate) fn check_drafters(entry: &CatalogEntry) -> Result<(), String> {
    let mut named_for = std::collections::HashSet::new();
    for drafter in &entry.drafters {
        let malformed = |what: String| Err(format!("the drafter {:?}: {what}", drafter.file));
        if let Err(what) = check_pinned_file(
            &drafter.repository,
            &drafter.revision,
            &drafter.file,
            &drafter.sha256,
            drafter.size,
        ) {
            return malformed(what.to_string());
        }
        if split_part_name(&drafter.file).is_some() {
            return malformed("it is a part of a split model".to_string());
        }
        let is_of_the_model = entry.sha256 == drafter.sha256
            || entry.parts.iter().any(|part| part.sha256 == drafter.sha256);
        if is_of_the_model {
            return malformed("it is a file of the model itself".to_string());
        }
        if drafter.machines.is_empty() {
            return malformed("no machine is named for it".to_string());
        }
        for machine in &drafter.machines {
            if !named_for.insert(*machine) {
                return malformed(format!("a drafter is named for {machine:?} already"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Catalog;
    use serde_json::{Value, json};

    fn drafter(digit: &str, machines: Value) -> Value {
        json!({
            "repository": "o/small", "revision": "1".repeat(40),
            "file": "small.gguf", "sha256": digit.repeat(64), "size": 5,
            "licence": "x", "machines": machines,
        })
    }

    fn catalog(drafters: Vec<Value>) -> Result<Catalog, String> {
        let catalog = json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": "m.gguf",
                "sha256": "a".repeat(64), "size": 10, "licence": "x",
                "drafters": drafters,
            }]
        });
        Catalog::from_bytes(catalog.to_string().as_bytes()).map_err(|error| error.to_string())
    }

    #[test]
    fn each_kind_of_machine_gets_the_drafter_measured_on_it() {
        let catalog = catalog(vec![
            drafter("b", json!(["x86-64-cpu", "arm64-cpu"])),
            drafter("c", json!(["cuda", "vulkan"])),
        ])
        .unwrap();
        let entry = &catalog.entries()[0];
        let digest_for = |machine| {
            entry
                .drafter_for(machine)
                .map(|drafter| drafter.sha256.clone())
        };
        assert_eq!(digest_for(MachineKind::X86_64Cpu), Some("b".repeat(64)));
        assert_eq!(digest_for(MachineKind::Arm64Cpu), Some("b".repeat(64)));
        assert_eq!(digest_for(MachineKind::Cuda), Some("c".repeat(64)));
        assert_eq!(digest_for(MachineKind::Vulkan), Some("c".repeat(64)));
        assert_eq!(digest_for(MachineKind::Metal), None);
    }

    #[test]
    fn a_drafter_that_is_not_pinned_or_named_twice_makes_the_catalog_malformed() {
        let changed = |key: &str, value: Value| {
            let mut changed = drafter("b", json!(["cuda"]));
            changed[key] = value;
            catalog(vec![changed]).unwrap_err()
        };
        for (key, value, reason) in [
            ("repository", json!("small"), "<owner>/<name>"),
            ("revision", json!("main"), "40-digit commit"),
            ("file", json!("../small.gguf"), "one GGUF file name"),
            (
                "file",
                json!("s-00001-of-00002.gguf"),
                "part of a split model",
            ),
            ("sha256", json!("B".repeat(64)), "lower-case hex"),
            ("sha256", json!("a".repeat(64)), "a file of the model"),
            ("size", json!(0), "size is zero"),
            ("machines", json!([]), "no machine"),
            ("machines", json!(["rocm"]), "rocm"),
        ] {
            let refused = changed(key, value);
            assert!(refused.contains(reason), "{key}: {refused}");
        }
        let twice = catalog(vec![
            drafter("b", json!(["cuda"])),
            drafter("c", json!(["cuda"])),
        ])
        .unwrap_err();
        assert!(twice.contains("already"), "{twice}");
    }
}
