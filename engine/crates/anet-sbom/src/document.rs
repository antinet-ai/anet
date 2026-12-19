//! The CycloneDX 1.7 document (SBOM-1, SBOM-2, SBOM-5, SBOM-7): a fixed
//! field order, sorted lists and a serial number derived from the content,
//! so the same inputs give the same bytes.

use crate::accelerators_lock::{AcceleratorItems, CardRequirements, PinnedItem};
use crate::bundled_deps::{BundledLibrary, COMPILING_CRATE, RUNTIME_DEPS_FOLDER};
use crate::bundles::BundleComponent;
use crate::cuda::CudaRelease;
use crate::graph::{CrateOrigin, ResolvedCrate};
use anet_trust::Sha256Digest;
use serde::Serialize;

pub const SPEC_VERSION: &str = "1.7";
const TOOL_NAME: &str = env!("CARGO_PKG_NAME");
const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");
const ENGINE_NAME: &str = "anet";

/// What the release process states about the build it describes.
pub struct Release {
    pub version: String,
    pub source_commit: String,
    pub repository: String,
    pub target: String,
    pub timestamp: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Bom {
    bom_format: &'static str,
    spec_version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    serial_number: Option<String>,
    version: u32,
    metadata: Metadata,
    components: Vec<Component>,
    dependencies: Vec<Dependency>,
}

#[derive(Serialize)]
struct Metadata {
    timestamp: String,
    tools: Tools,
    component: Component,
}

#[derive(Serialize)]
struct Tools {
    components: Vec<Component>,
}

#[derive(Serialize)]
struct Component {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(rename = "bom-ref")]
    bom_ref: String,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    hashes: Vec<Hash>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    licenses: Vec<LicenseExpression>,
    #[serde(skip_serializing_if = "Option::is_none")]
    purl: Option<String>,
    #[serde(rename = "externalReferences", skip_serializing_if = "Vec::is_empty")]
    external_references: Vec<ExternalReference>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    components: Vec<Component>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    properties: Vec<Property>,
}

#[derive(Serialize)]
struct Hash {
    alg: &'static str,
    content: String,
}

#[derive(Serialize)]
struct LicenseExpression {
    expression: String,
}

#[derive(Serialize)]
struct ExternalReference {
    url: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct Property {
    name: String,
    value: String,
}

#[derive(Serialize)]
struct Dependency {
    #[serde(rename = "ref")]
    reference: String,
    #[serde(rename = "dependsOn")]
    depends_on: Vec<String>,
}

fn sha256(digest: &Sha256Digest) -> Hash {
    Hash {
        alg: "SHA-256",
        content: digest.to_string(),
    }
}

fn property(name: &str, value: impl Into<String>) -> Property {
    Property {
        name: name.to_string(),
        value: value.into(),
    }
}

fn cargo_purl(name: &str, version: &str) -> String {
    format!("pkg:cargo/{name}@{version}")
}

/// Cargo documents a slash between licences as a choice; SPDX writes `OR`.
fn license_expression(license: &str) -> String {
    license
        .split('/')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn crate_component(resolved: &ResolvedCrate) -> Component {
    let purl = cargo_purl(&resolved.name, &resolved.version);
    let (hashes, mut properties) = match &resolved.origin {
        CrateOrigin::Registry { checksum } => (
            vec![Hash {
                alg: "SHA-256",
                content: checksum.clone(),
            }],
            Vec::new(),
        ),
        CrateOrigin::Path { relative_path } => (
            Vec::new(),
            vec![property("anet:source", relative_path.clone())],
        ),
    };
    if resolved.is_workspace_member {
        properties.push(property("anet:workspace-member", "true"));
    }
    Component {
        kind: "library",
        bom_ref: purl.clone(),
        name: resolved.name.clone(),
        version: Some(resolved.version.clone()),
        hashes,
        licenses: resolved
            .license
            .as_deref()
            .map(|license| LicenseExpression {
                expression: license_expression(license),
            })
            .into_iter()
            .collect(),
        purl: Some(purl),
        external_references: Vec::new(),
        components: Vec::new(),
        properties,
    }
}

fn bundle_purl(bundle: &BundleComponent) -> String {
    format!(
        "pkg:generic/anet-{}@{}?checksum=sha256:{}",
        bundle.role_name, bundle.version, bundle.digest
    )
}

fn bundle_component(bundle: &BundleComponent) -> Component {
    let purl = bundle_purl(bundle);
    let kind = if bundle.role.is_inference_runtime() {
        "library"
    } else {
        "machine-learning-model"
    };
    let mut properties = vec![
        property("anet:bundle-role", bundle.role_name.clone()),
        property(
            "anet:bundle-kind",
            format!("{:?}", bundle.kind).to_ascii_lowercase(),
        ),
        property("anet:signer", bundle.signer.clone()),
    ];
    if let Some(base) = bundle.base_bundle {
        properties.push(property("anet:base-bundle", base.to_string()));
    }
    if let Some(openvino_version) = &bundle.openvino_version {
        properties.push(property("anet:openvino-version", openvino_version.clone()));
    }
    let files = bundle
        .files
        .iter()
        .map(|file| Component {
            kind: "file",
            bom_ref: format!("{purl}#{}", file.name),
            name: file.name.clone(),
            version: None,
            hashes: vec![sha256(&file.sha256)],
            licenses: Vec::new(),
            purl: None,
            external_references: Vec::new(),
            components: Vec::new(),
            properties: vec![property("anet:size", file.size.to_string())],
        })
        .collect();
    Component {
        kind,
        bom_ref: purl.clone(),
        name: format!("anet-{}", bundle.role_name),
        version: Some(bundle.version.to_string()),
        hashes: vec![sha256(&bundle.digest)],
        licenses: Vec::new(),
        purl: Some(purl),
        external_references: Vec::new(),
        components: files,
        properties,
    }
}

fn pinned_item_reference(item: &PinnedItem) -> String {
    format!("anet-accelerators-lock:{}@{}", item.name, item.version)
}

/// A pinned item of the accelerators lock (specs/0104, CFU-3): its type
/// follows its kind, and its hash is that of what the lock fetched.
fn pinned_item_component(item: &PinnedItem) -> Component {
    let kind = match item.kind.as_str() {
        "model" => "machine-learning-model",
        "font" => "file",
        _ => "library",
    };
    Component {
        kind,
        bom_ref: pinned_item_reference(item),
        name: item.name.clone(),
        version: Some(item.version.clone()),
        hashes: vec![sha256(&item.sha256)],
        licenses: vec![LicenseExpression {
            expression: item.licence.clone(),
        }],
        purl: None,
        external_references: vec![ExternalReference {
            url: item.url.clone(),
            kind: "distribution",
        }],
        components: Vec::new(),
        properties: vec![property("anet:lock-kind", item.kind.clone())],
    }
}

fn bundled_library_reference(library: &BundledLibrary) -> String {
    format!("anet-bundled:{}@{}", library.name, library.version)
}

/// A library the runtime compiles in unedited from its `deps/` folder (specs/0148, PUB-13). A
/// single-file library carries that file's hash; every file and its hash is also a property.
fn bundled_library_component(library: &BundledLibrary) -> Component {
    let hashes = match library.files.as_slice() {
        [only] => vec![sha256(&only.sha256)],
        _ => Vec::new(),
    };
    let mut properties = vec![property("anet:source", RUNTIME_DEPS_FOLDER)];
    properties.extend(
        library
            .files
            .iter()
            .map(|file| property("anet:file", format!("{} sha256:{}", file.path, file.sha256))),
    );
    Component {
        kind: "library",
        bom_ref: bundled_library_reference(library),
        name: library.name.clone(),
        version: Some(library.version.clone()),
        hashes,
        licenses: vec![LicenseExpression {
            expression: library.licence.clone(),
        }],
        purl: None,
        external_references: vec![ExternalReference {
            url: library.url.clone(),
            kind: "distribution",
        }],
        components: Vec::new(),
        properties,
    }
}

fn card_driver_reference(requirements: &CardRequirements) -> String {
    format!(
        "anet-npu-card-driver:{}@{}",
        requirements.line, requirements.driver_version
    )
}

fn card_firmware_reference(requirements: &CardRequirements) -> String {
    format!(
        "anet-npu-card-firmware:{}@{}",
        requirements.line, requirements.firmware_major
    )
}

/// The site software the card runtime needs (specs/0104, CFU-3): the kernel
/// driver at exactly the runtime's version, which the runtime checks at
/// start, and the card firmware of the line's major version.
fn card_requirement_components(requirements: &CardRequirements) -> [Component; 2] {
    let requirement =
        |reference: String, kind: &'static str, name: &str, version: &str, scope: &str| Component {
            kind,
            bom_ref: reference,
            name: name.to_string(),
            version: Some(version.to_string()),
            hashes: Vec::new(),
            licenses: Vec::new(),
            purl: None,
            external_references: Vec::new(),
            components: Vec::new(),
            properties: vec![
                property("anet:accelerators-line", requirements.line.clone()),
                property("anet:required-version", scope),
                property("anet:installed-by", "site"),
            ],
        };
    [
        requirement(
            card_driver_reference(requirements),
            "device-driver",
            "npu-card-kernel-driver",
            &requirements.driver_version,
            "exact",
        ),
        requirement(
            card_firmware_reference(requirements),
            "firmware",
            "npu-card-firmware",
            &requirements.firmware_major,
            "major",
        ),
    ]
}

fn cuda_library_reference(name: &str, cuda: &CudaRelease) -> String {
    format!("anet-cuda:{name}@{}", cuda.toolkit_version)
}

fn cuda_driver_reference(cuda: &CudaRelease) -> String {
    format!("anet-cuda-driver@{}", cuda.driver_minimum)
}

/// The CUDA runtime and cuBLAS linked statically into a CUDA release, and
/// the driver it needs (specs/0106, CRL-5).
fn cuda_components(cuda: &CudaRelease) -> Vec<Component> {
    let library = |name: &str| Component {
        kind: "library",
        bom_ref: cuda_library_reference(name, cuda),
        name: name.to_string(),
        version: Some(cuda.toolkit_version.clone()),
        hashes: Vec::new(),
        licenses: Vec::new(),
        purl: None,
        external_references: Vec::new(),
        components: Vec::new(),
        properties: vec![
            property("anet:linked", "static"),
            property("anet:cuda-toolkit", cuda.toolkit_version.clone()),
        ],
    };
    vec![
        library("cuda-runtime"),
        library("cublas"),
        library("cublaslt"),
        Component {
            kind: "device-driver",
            bom_ref: cuda_driver_reference(cuda),
            name: "nvidia-driver".to_string(),
            version: Some(cuda.driver_minimum.clone()),
            hashes: Vec::new(),
            licenses: Vec::new(),
            purl: None,
            external_references: Vec::new(),
            components: Vec::new(),
            properties: vec![
                property("anet:required-version", "minimum-cuda"),
                property("anet:installed-by", "site"),
            ],
        },
    ]
}

fn engine_component(release: &Release) -> Component {
    let bom_ref = format!("{ENGINE_NAME}@{}", release.version);
    Component {
        kind: "application",
        bom_ref,
        name: ENGINE_NAME.to_string(),
        version: Some(release.version.clone()),
        hashes: Vec::new(),
        licenses: Vec::new(),
        purl: None,
        external_references: vec![ExternalReference {
            url: format!("{}@{}", release.repository, release.source_commit),
            kind: "vcs",
        }],
        components: Vec::new(),
        properties: vec![
            property("anet:source-commit", release.source_commit.clone()),
            property("anet:target", release.target.clone()),
        ],
    }
}

fn tool_component() -> Component {
    Component {
        kind: "application",
        bom_ref: format!("{TOOL_NAME}@{TOOL_VERSION}"),
        name: TOOL_NAME.to_string(),
        version: Some(TOOL_VERSION.to_string()),
        hashes: Vec::new(),
        licenses: Vec::new(),
        purl: None,
        external_references: Vec::new(),
        components: Vec::new(),
        properties: Vec::new(),
    }
}

/// The document bytes: pretty JSON with the serial number derived from the
/// SHA-256 of the same document written without one.
pub fn write_bom(
    release: &Release,
    crates: &[ResolvedCrate],
    bundles: &[BundleComponent],
    bundled_libraries: &[BundledLibrary],
    accelerators: Option<&AcceleratorItems>,
    cuda: Option<&CudaRelease>,
) -> Result<Vec<u8>, serde_json::Error> {
    let engine = engine_component(release);
    let mut components: Vec<Component> = crates.iter().map(crate_component).collect();
    components.extend(bundles.iter().map(bundle_component));
    components.extend(bundled_libraries.iter().map(bundled_library_component));
    let bundled_references: Vec<String> = bundled_libraries
        .iter()
        .map(bundled_library_reference)
        .collect();
    let accelerator_externals = accelerators.map_or(&[][..], |items| items.externals.as_slice());
    components.extend(accelerator_externals.iter().map(pinned_item_component));
    let mut accelerator_references: Vec<String> = accelerator_externals
        .iter()
        .map(pinned_item_reference)
        .collect();
    if let Some(items) = accelerators {
        components.extend(card_requirement_components(&items.requirements));
        accelerator_references.push(card_driver_reference(&items.requirements));
        accelerator_references.push(card_firmware_reference(&items.requirements));
    }
    if let Some(cuda) = cuda {
        components.extend(cuda_components(cuda));
        for name in ["cuda-runtime", "cublas", "cublaslt"] {
            accelerator_references.push(cuda_library_reference(name, cuda));
        }
        accelerator_references.push(cuda_driver_reference(cuda));
    }
    components.sort_by(|left, right| left.bom_ref.cmp(&right.bom_ref));

    let mut dependencies: Vec<Dependency> = Vec::with_capacity(components.len() + 1);
    dependencies.push(Dependency {
        reference: engine.bom_ref.clone(),
        depends_on: crates
            .iter()
            .filter(|resolved| resolved.is_workspace_member)
            .map(|resolved| cargo_purl(&resolved.name, &resolved.version))
            .chain(accelerator_references.iter().cloned())
            .collect(),
    });
    for reference in accelerator_references {
        dependencies.push(Dependency {
            reference,
            depends_on: Vec::new(),
        });
    }
    for resolved in crates {
        let mut depends_on: Vec<String> = resolved
            .depends_on
            .iter()
            .map(|key| format!("pkg:cargo/{key}"))
            .collect();
        if resolved.name == COMPILING_CRATE {
            depends_on.extend(bundled_references.iter().cloned());
        }
        dependencies.push(Dependency {
            reference: cargo_purl(&resolved.name, &resolved.version),
            depends_on,
        });
    }
    for reference in &bundled_references {
        dependencies.push(Dependency {
            reference: reference.clone(),
            depends_on: Vec::new(),
        });
    }
    for bundle in bundles {
        let purl = bundle_purl(bundle);
        dependencies.push(Dependency {
            reference: purl.clone(),
            depends_on: Vec::new(),
        });
        for file in &bundle.files {
            dependencies.push(Dependency {
                reference: format!("{purl}#{}", file.name),
                depends_on: Vec::new(),
            });
        }
    }
    dependencies.sort_by(|left, right| left.reference.cmp(&right.reference));
    for dependency in &mut dependencies {
        dependency.depends_on.sort();
        dependency.depends_on.dedup();
    }

    let mut bom = Bom {
        bom_format: "CycloneDX",
        spec_version: SPEC_VERSION,
        serial_number: None,
        version: 1,
        metadata: Metadata {
            timestamp: release.timestamp.clone(),
            tools: Tools {
                components: vec![tool_component()],
            },
            component: engine,
        },
        components,
        dependencies,
    };
    let without_serial = serde_json::to_vec_pretty(&bom)?;
    bom.serial_number = Some(serial_number(&without_serial));
    serde_json::to_vec_pretty(&bom)
}

/// A name-based UUID (RFC 4122 version 5 bits) whose first 16 bytes are the
/// SHA-256 of the document, so a reviewer can recompute it.
fn serial_number(document: &[u8]) -> String {
    let digest = Sha256Digest::of_bytes(document);
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest.as_bytes()[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// What `verify` prints about a document.
pub struct Summary {
    pub serial_number: String,
    pub name: String,
    pub version: String,
    pub target: String,
    pub component_count: usize,
}

pub fn summary(document: &[u8]) -> Result<Summary, String> {
    let value: serde_json::Value =
        serde_json::from_slice(document).map_err(|error| error.to_string())?;
    let text = |pointer: &str| {
        value
            .pointer(pointer)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("no string at {pointer}"))
    };
    if text("/bomFormat")? != "CycloneDX" || text("/specVersion")? != SPEC_VERSION {
        return Err(format!("not a CycloneDX {SPEC_VERSION} document"));
    }
    let target = value
        .pointer("/metadata/component/properties")
        .and_then(serde_json::Value::as_array)
        .and_then(|properties| {
            properties.iter().find_map(|entry| {
                (entry.get("name")?.as_str()? == "anet:target")
                    .then(|| entry.get("value")?.as_str().map(str::to_string))
                    .flatten()
            })
        })
        .ok_or_else(|| "no anet:target property".to_string())?;
    Ok(Summary {
        serial_number: text("/serialNumber")?,
        name: text("/metadata/component/name")?,
        version: text("/metadata/component/version")?,
        target,
        component_count: value
            .pointer("/components")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len),
    })
}
