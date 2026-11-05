//! The crates compiled into a release (SBOM-3 to SBOM-5): `cargo metadata`
//! gives the resolved graph and the licences, `Cargo.lock` gives the
//! checksum of every registry crate's `.crate` file.

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error("Could not run cargo metadata in {engine}: {source}")]
    CargoNotRun {
        engine: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cargo metadata failed in {engine}: {stderr}")]
    CargoFailed { engine: PathBuf, stderr: String },
    #[error("cargo metadata gave output this tool cannot read: {0}")]
    MalformedMetadata(#[source] serde_json::Error),
    #[error("Could not read {path}: {source}")]
    LockUnreadable {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Cargo.lock line {line} is not a package field this tool reads: {text}")]
    MalformedLock { line: usize, text: String },
    #[error("The registry package {name} {version} has no checksum in Cargo.lock")]
    ChecksumMissing { name: String, version: String },
    #[error("The resolved graph names package {0}, which cargo metadata did not describe")]
    PackageMissing(String),
    #[error("cargo metadata gave no resolved graph; it must be run with a lock file")]
    NoResolve,
    #[error("{0} is marked release = false, but a shipped crate depends on it, so it would ship")]
    UnreleasedMemberShipped(String),
}

/// One crate of the release, with what the bill of materials says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCrate {
    pub name: String,
    pub version: String,
    pub license: Option<String>,
    pub origin: CrateOrigin,
    pub is_workspace_member: bool,
    /// The crates this one depends on through normal and build edges, as
    /// `name@version`.
    pub depends_on: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrateOrigin {
    /// A registry crate, with the SHA-256 of its `.crate` file from `Cargo.lock`.
    Registry { checksum: String },
    /// A path crate, named by its directory relative to the engine.
    Path { relative_path: String },
}

impl ResolvedCrate {
    pub fn key(&self) -> String {
        format!("{}@{}", self.name, self.version)
    }
}

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: Vec<String>,
    workspace_root: PathBuf,
    resolve: Option<Resolve>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    version: String,
    id: String,
    source: Option<String>,
    license: Option<String>,
    manifest_path: PathBuf,
    metadata: Option<PackageMetadata>,
}

/// A package's `[package.metadata]` table; other tools' keys are ignored.
#[derive(Deserialize)]
struct PackageMetadata {
    anet: Option<AnetMetadata>,
}

/// `[package.metadata.anet]`: `release = false` keeps a workspace member
/// out of the release (specs/0017 REV-9).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnetMetadata {
    release: bool,
}

impl Package {
    fn is_released(&self) -> bool {
        self.metadata
            .as_ref()
            .and_then(|metadata| metadata.anet.as_ref())
            .is_none_or(|anet| anet.release)
    }
}

#[derive(Deserialize)]
struct Resolve {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
    deps: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    pkg: String,
    dep_kinds: Vec<DependencyKind>,
}

#[derive(Deserialize)]
struct DependencyKind {
    kind: Option<String>,
}

/// An edge the release follows: a normal dependency (`kind` absent) or a
/// build dependency. Development dependencies are left out (SBOM-4).
fn is_shipped_edge(dependency: &Dependency) -> bool {
    dependency
        .dep_kinds
        .iter()
        .any(|kind| kind.kind.as_deref() != Some("dev"))
}

/// The workspace members the release starts from: every member except one
/// whose manifest says `[package.metadata.anet] release = false`, such as
/// the crate of shared test fixtures (specs/0017 REV-9). The rule is a
/// marker and not the dependency graph, because a shipped library such as
/// `anet-grammar-macro` may also be used by other members only in tests.
fn shipped_workspace_members<'metadata>(
    workspace_members: &'metadata [String],
    packages: &BTreeMap<&str, &'metadata Package>,
) -> Result<Vec<&'metadata str>, GraphError> {
    let mut shipped = Vec::with_capacity(workspace_members.len());
    for member in workspace_members {
        let package = packages
            .get(member.as_str())
            .ok_or_else(|| GraphError::PackageMissing(member.clone()))?;
        if package.is_released() {
            shipped.push(member.as_str());
        }
    }
    Ok(shipped)
}

/// Every crate the shipped workspace members reach for `target`, sorted by
/// name and version.
pub fn resolved_crates(engine: &Path, target: &str) -> Result<Vec<ResolvedCrate>, GraphError> {
    let metadata = cargo_metadata(engine, target)?;
    let checksums = lock_checksums(&metadata.workspace_root.join("Cargo.lock"))?;
    let packages: BTreeMap<&str, &Package> = metadata
        .packages
        .iter()
        .map(|package| (package.id.as_str(), package))
        .collect();
    let resolve = metadata.resolve.as_ref().ok_or(GraphError::NoResolve)?;
    let nodes: BTreeMap<&str, &Node> = resolve
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();

    let mut reached: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> =
        shipped_workspace_members(&metadata.workspace_members, &packages)?
            .into_iter()
            .collect();
    while let Some(id) = queue.pop_front() {
        if !reached.insert(id) {
            continue;
        }
        let node = nodes
            .get(id)
            .ok_or_else(|| GraphError::PackageMissing(id.to_string()))?;
        for dependency in node
            .deps
            .iter()
            .filter(|dependency| is_shipped_edge(dependency))
        {
            queue.push_back(dependency.pkg.as_str());
        }
    }

    let mut crates = Vec::with_capacity(reached.len());
    for id in &reached {
        let package = packages
            .get(id)
            .ok_or_else(|| GraphError::PackageMissing((*id).to_string()))?;
        if !package.is_released() {
            return Err(GraphError::UnreleasedMemberShipped(package.name.clone()));
        }
        let node = nodes
            .get(id)
            .ok_or_else(|| GraphError::PackageMissing((*id).to_string()))?;
        let mut depends_on: Vec<String> = node
            .deps
            .iter()
            .filter(|dependency| is_shipped_edge(dependency))
            .map(|dependency| {
                packages
                    .get(dependency.pkg.as_str())
                    .map(|package| format!("{}@{}", package.name, package.version))
                    .ok_or_else(|| GraphError::PackageMissing(dependency.pkg.clone()))
            })
            .collect::<Result<_, _>>()?;
        depends_on.sort();
        depends_on.dedup();
        let origin = if package.source.is_some() {
            let checksum = checksums
                .get(&(package.name.clone(), package.version.clone()))
                .cloned()
                .ok_or_else(|| GraphError::ChecksumMissing {
                    name: package.name.clone(),
                    version: package.version.clone(),
                })?;
            CrateOrigin::Registry { checksum }
        } else {
            CrateOrigin::Path {
                relative_path: relative_crate_path(
                    &metadata.workspace_root,
                    &package.manifest_path,
                ),
            }
        };
        crates.push(ResolvedCrate {
            name: package.name.clone(),
            version: package.version.clone(),
            license: package.license.clone(),
            origin,
            is_workspace_member: metadata.workspace_members.contains(&package.id),
            depends_on,
        });
    }
    crates.sort_by_key(ResolvedCrate::key);
    Ok(crates)
}

fn relative_crate_path(workspace_root: &Path, manifest_path: &Path) -> String {
    let directory = manifest_path.parent().unwrap_or(manifest_path);
    let relative = directory.strip_prefix(workspace_root).unwrap_or(directory);
    relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn cargo_metadata(engine: &Path, target: &str) -> Result<Metadata, GraphError> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--offline",
            "--filter-platform",
            target,
        ])
        .current_dir(engine)
        .output()
        .map_err(|source| GraphError::CargoNotRun {
            engine: engine.to_path_buf(),
            source,
        })?;
    if !output.status.success() {
        return Err(GraphError::CargoFailed {
            engine: engine.to_path_buf(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    serde_json::from_slice(&output.stdout).map_err(GraphError::MalformedMetadata)
}

/// The `checksum` of every `[[package]]` block of a version 3 or 4
/// `Cargo.lock`, keyed by name and version.
fn lock_checksums(path: &Path) -> Result<BTreeMap<(String, String), String>, GraphError> {
    let text = std::fs::read_to_string(path).map_err(|source| GraphError::LockUnreadable {
        path: path.to_path_buf(),
        source,
    })?;
    let mut checksums = BTreeMap::new();
    let mut name = None;
    let mut version = None;
    let mut in_package = false;
    for (index, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            in_package = true;
            name = None;
            version = None;
            continue;
        }
        if line.starts_with('[') {
            in_package = false;
            continue;
        }
        if !in_package || line.is_empty() {
            continue;
        }
        let Some((field, value)) = line.split_once(" = ") else {
            // Dependency lists and other multi-line values of the block.
            continue;
        };
        let unquoted = |value: &str| {
            value
                .strip_prefix('"')
                .and_then(|value| value.strip_suffix('"'))
                .map(str::to_string)
                .ok_or_else(|| GraphError::MalformedLock {
                    line: index + 1,
                    text: raw_line.to_string(),
                })
        };
        match field {
            "name" => name = Some(unquoted(value)?),
            "version" => version = Some(unquoted(value)?),
            "checksum" => {
                let (Some(name), Some(version)) = (name.clone(), version.clone()) else {
                    return Err(GraphError::MalformedLock {
                        line: index + 1,
                        text: raw_line.to_string(),
                    });
                };
                checksums.insert((name, version), unquoted(value)?);
            }
            _ => {}
        }
    }
    Ok(checksums)
}
