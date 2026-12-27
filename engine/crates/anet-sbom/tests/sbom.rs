//! Tests for specs/0006. They run the built binary on this engine workspace
//! with signed test bundles and validate every document against the
//! official CycloneDX 1.7 schema stored under `tests/schema`.

use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{BundleKind, ModelRole, SignerKeyPair};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BINARY: &str = env!("CARGO_BIN_EXE_anet-sbom");

fn engine_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the engine directory exists")
}

fn host_triple() -> String {
    let vendor_os = match std::env::consts::OS {
        "macos" => "apple-darwin",
        "linux" => "unknown-linux-gnu",
        "windows" => "pc-windows-msvc",
        "android" => "linux-android",
        other => panic!("no target triple known for {other}"),
    };
    format!("{}-{vendor_os}", std::env::consts::ARCH)
}

struct Vendor {
    workspace: tempfile::TempDir,
    key_path: PathBuf,
    anchors_path: PathBuf,
    signer: SignerKeyPair,
}

impl Vendor {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let signer = SignerKeyPair::generate().expect("Failed to generate a test key");
        let key_path = workspace.path().join("signing-key.json");
        let anchors_path = workspace.path().join("public-key.json");
        std::fs::write(&key_path, signer.to_secret_json().unwrap()).unwrap();
        std::fs::write(
            &anchors_path,
            signer.public_keys().unwrap().to_json().unwrap(),
        )
        .unwrap();
        Self {
            workspace,
            key_path,
            anchors_path,
            signer,
        }
    }

    fn bundle(&self, name: &str, spec: &BundleSpec, files: &[(&str, &[u8])]) -> PathBuf {
        self.bundle_signed_by(name, spec, files, &self.signer)
    }

    fn bundle_signed_by(
        &self,
        name: &str,
        spec: &BundleSpec,
        files: &[(&str, &[u8])],
        signer: &SignerKeyPair,
    ) -> PathBuf {
        let directory = self.workspace.path().join(name);
        std::fs::create_dir(&directory).unwrap();
        for (file_name, bytes) in files {
            std::fs::write(directory.join(file_name), bytes).unwrap();
        }
        sign_bundle_directory(&directory, spec, signer).expect("Failed to sign the test bundle");
        directory
    }

    fn model_bundle(&self) -> PathBuf {
        self.bundle(
            "quality-model",
            &spec(ModelRole::new("quality-check").unwrap(), "model.xml"),
            &[("model.xml", b"<net/>"), ("model.bin", b"\x00\x00\x80\x3f")],
        )
    }

    fn runtime_bundle(&self) -> PathBuf {
        self.bundle(
            "runtime",
            &spec(ModelRole::inference_runtime(), "runtime.json"),
            &[
                (
                    "runtime.json",
                    br#"{"format_version":1,"openvino_version":"2026.4.1","load_order":["libopenvino_c.so.2641"],"plugins_registry":"plugins.xml"}"#,
                ),
                ("libopenvino_c.so.2641", b"not really a library"),
                ("plugins.xml", b"<ie><plugins/></ie>"),
            ],
        )
    }

    fn write_arguments(&self, out: &Path, bundles: &[&Path]) -> Vec<String> {
        let mut arguments: Vec<String> = [
            "write",
            "--engine",
            engine_dir().to_str().unwrap(),
            "--target",
            &host_triple(),
            "--release-version",
            "2026.11.0",
            "--source-commit",
            "64a1bfa0000000000000000000000000deadbeef",
            "--repository",
            "https://github.com/antinet-ai/antinet",
            "--timestamp",
            "2026-11-03T12:00:00Z",
            "--key",
            self.key_path.to_str().unwrap(),
            "--anchors",
            self.anchors_path.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .map(str::to_string)
        .to_vec();
        for bundle in bundles {
            arguments.push("--bundle".to_string());
            arguments.push(bundle.to_str().unwrap().to_string());
        }
        arguments
    }

    fn out_path(&self, name: &str) -> PathBuf {
        self.workspace.path().join(name)
    }
}

fn spec(role: ModelRole, entry: &str) -> BundleSpec {
    BundleSpec {
        role,
        kind: BundleKind::Base,
        version: 1,
        base_bundle: None,
        entry: entry.to_string(),
    }
}

fn run(arguments: &[String]) -> Output {
    Command::new(BINARY)
        .args(arguments)
        .output()
        .expect("Failed to run anet-sbom")
}

fn run_ok(arguments: &[String]) -> Output {
    let output = run(arguments);
    assert!(
        output.status.success(),
        "anet-sbom failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn run_refused(arguments: &[String]) -> String {
    let output = run(arguments);
    assert!(!output.status.success(), "anet-sbom did not refuse");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn schema_validator() -> jsonschema::Validator {
    let schema_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/schema");
    let load = |name: &str| -> Value {
        serde_json::from_str(&std::fs::read_to_string(schema_dir.join(name)).unwrap()).unwrap()
    };
    let bom = load("bom-1.7.schema.json");
    let mut options = jsonschema::options().with_draft(jsonschema::Draft::Draft7);
    for name in [
        "spdx.schema.json",
        "jsf-0.82.schema.json",
        "cryptography-defs.schema.json",
    ] {
        options = options.with_resource(
            format!("http://cyclonedx.org/schema/{name}"),
            jsonschema::Resource::from_contents(load(name)),
        );
    }
    options.build(&bom).expect("the CycloneDX schema compiles")
}

fn read_document(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).expect("the document is JSON")
}

fn component<'doc>(document: &'doc Value, bom_ref: &str) -> &'doc Value {
    document["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|component| component["bom-ref"] == bom_ref)
        .unwrap_or_else(|| panic!("no component {bom_ref}"))
}

fn property<'doc>(component: &'doc Value, name: &str) -> Option<&'doc str> {
    component["properties"]
        .as_array()?
        .iter()
        .find(|entry| entry["name"] == name)
        .and_then(|entry| entry["value"].as_str())
}

fn dependencies_of<'doc>(document: &'doc Value, bom_ref: &str) -> Vec<&'doc str> {
    document["dependencies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["ref"] == bom_ref)
        .unwrap_or_else(|| panic!("no dependencies entry for {bom_ref}"))["dependsOn"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect()
}

fn lock_checksum(name: &str, version: &str) -> String {
    // A Windows checkout may have CRLF line endings.
    let lock = std::fs::read_to_string(engine_dir().join("Cargo.lock"))
        .unwrap()
        .replace("\r\n", "\n");
    let block_start = lock
        .find(&format!("name = \"{name}\"\nversion = \"{version}\""))
        .expect("the crate is in Cargo.lock");
    let block = &lock[block_start..];
    let checksum_start = block.find("checksum = \"").unwrap() + "checksum = \"".len();
    block[checksum_start..checksum_start + 64].to_string()
}

/// SBOM-1 to SBOM-6: one run on the engine with a model and a runtime
/// bundle, validated against the schema and read back.
#[test]
fn document_describes_the_engine_its_crates_and_its_bundles() {
    let vendor = Vendor::new();
    let model = vendor.model_bundle();
    let runtime = vendor.runtime_bundle();
    let out = vendor.out_path("release.cdx.json");
    run_ok(&vendor.write_arguments(&out, &[&model, &runtime]));
    let document = read_document(&out);

    let validator = schema_validator();
    let errors: Vec<String> = validator
        .iter_errors(&document)
        .map(|error| error.to_string())
        .collect();
    assert!(errors.is_empty(), "schema errors: {errors:#?}");

    assert_eq!(document["bomFormat"], "CycloneDX");
    assert_eq!(document["specVersion"], "1.7");
    assert_eq!(document["metadata"]["timestamp"], "2026-11-03T12:00:00Z");
    assert_eq!(document["metadata"]["component"]["name"], "anet");
    assert_eq!(document["metadata"]["component"]["version"], "2026.11.0");
    assert_eq!(
        document["metadata"]["component"]["externalReferences"][0]["url"],
        "https://github.com/antinet-ai/antinet@64a1bfa0000000000000000000000000deadbeef"
    );
    assert_eq!(
        document["metadata"]["tools"]["components"][0]["name"],
        "anet-sbom"
    );

    let openvino_sys = component(&document, "pkg:cargo/openvino-sys@0.11.1");
    assert_eq!(openvino_sys["type"], "library");
    assert_eq!(openvino_sys["hashes"][0]["alg"], "SHA-256");
    assert_eq!(
        openvino_sys["hashes"][0]["content"],
        lock_checksum("openvino-sys", "0.11.1")
    );
    assert_eq!(openvino_sys["licenses"][0]["expression"], "Apache-2.0");
    assert!(
        dependencies_of(&document, "pkg:cargo/anet-decide@0.1.0")
            .contains(&"pkg:cargo/openvino-sys@0.11.1")
    );

    let lm_runtime = component(&document, "pkg:cargo/anet-lm@0.1.0");
    assert!(lm_runtime.get("hashes").is_none(), "{lm_runtime}");
    assert_eq!(property(lm_runtime, "anet:source"), Some("runtime/lm"));
    let lm_runtime_sys = component(&document, "pkg:cargo/anet-lm-sys@0.1.0");
    assert!(lm_runtime_sys.get("hashes").is_none(), "{lm_runtime_sys}");
    assert_eq!(
        property(lm_runtime_sys, "anet:source"),
        Some("runtime/lm-sys")
    );
    let json = component(&document, "anet-bundled:nlohmann-json@3.12.0");
    assert_eq!(json["licenses"][0]["expression"], "MIT");
    assert_eq!(
        property(json, "anet:source"),
        Some("runtime/lm-sys/native/deps")
    );
    assert!(
        dependencies_of(&document, "pkg:cargo/anet-lm-sys@0.1.0")
            .contains(&"anet-bundled:nlohmann-json@3.12.0")
    );
    let trust = component(&document, "pkg:cargo/anet-trust@0.1.0");
    assert_eq!(property(trust, "anet:source"), Some("crates/anet-trust"));
    assert_eq!(property(trust, "anet:workspace-member"), Some("true"));
    assert!(
        document["components"]
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| entry["name"] != "jpeg-encoder"),
        "a development dependency was listed"
    );
    assert!(
        document["components"]
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| entry["name"] != "anet-test-support"),
        "a workspace member used only by tests was listed"
    );

    let engine_dependencies = dependencies_of(&document, "anet@2026.11.0");
    for member in [
        "anet-access",
        "anet-alarms",
        "anet-audit",
        "anet-cli",
        "anet-decide",
        "anet-engine",
        "anet-explain",
        "anet-host",
        "anet-pipeline",
        "anet-records",
        "anet-sbom",
        "anet-sensors",
        "anet-serve",
        "anet-sign",
        "anet-trust",
    ] {
        assert!(
            engine_dependencies.contains(&format!("pkg:cargo/{member}@0.1.0").as_str()),
            "the engine does not depend on {member}: {engine_dependencies:?}"
        );
    }
    for entry in document["components"].as_array().unwrap() {
        dependencies_of(&document, entry["bom-ref"].as_str().unwrap());
    }

    let model_ref = document["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "anet-quality-check")
        .expect("the model bundle is listed")["bom-ref"]
        .as_str()
        .unwrap()
        .to_string();
    let model_component = component(&document, &model_ref);
    assert_eq!(model_component["type"], "machine-learning-model");
    assert_eq!(model_component["version"], "1");
    assert!(model_ref.starts_with("pkg:generic/anet-quality-check@1?checksum=sha256:"));
    assert_eq!(
        model_component["hashes"][0]["content"].as_str().unwrap(),
        &model_ref["pkg:generic/anet-quality-check@1?checksum=sha256:".len()..]
    );
    assert_eq!(property(model_component, "anet:signer"), Some("vendor"));
    let files = model_component["components"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["type"], "file");
    assert_eq!(files[0]["name"], "model.bin");
    assert_eq!(files[0]["hashes"][0]["content"].as_str().unwrap().len(), 64);
    assert_eq!(property(&files[0], "anet:size"), Some("4"));

    let runtime_component = document["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "anet-inference-runtime")
        .expect("the runtime bundle is listed");
    assert_eq!(runtime_component["type"], "library");
    assert_eq!(
        property(runtime_component, "anet:openvino-version"),
        Some("2026.4.1")
    );
}

/// SBOM-6: bundles the tool must refuse.
#[test]
fn bundles_that_are_not_what_was_signed_are_refused() {
    let vendor = Vendor::new();
    let other_signer = SignerKeyPair::generate().unwrap();
    let foreign = vendor.bundle_signed_by(
        "foreign",
        &spec(ModelRole::new("vision-defects").unwrap(), "model.xml"),
        &[("model.xml", b"<net/>"), ("model.bin", b"1234")],
        &other_signer,
    );
    let out = vendor.out_path("foreign.cdx.json");
    let stderr = run_refused(&vendor.write_arguments(&out, &[&foreign]));
    assert!(stderr.contains("not signed by a trusted key"), "{stderr}");
    assert!(!out.exists());

    let changed = vendor.bundle(
        "changed",
        &spec(ModelRole::new("vision-defects").unwrap(), "model.xml"),
        &[("model.xml", b"<net/>"), ("model.bin", b"1234")],
    );
    std::fs::write(changed.join("model.bin"), b"4321").unwrap();
    let stderr = run_refused(&vendor.write_arguments(&out, &[&changed]));
    assert!(stderr.contains("does not match the digest"), "{stderr}");
    assert!(!out.exists());

    let extra = vendor.bundle(
        "extra",
        &spec(ModelRole::new("vision-defects").unwrap(), "model.xml"),
        &[("model.xml", b"<net/>"), ("model.bin", b"1234")],
    );
    std::fs::write(extra.join("notes.txt"), b"stray").unwrap();
    let stderr = run_refused(&vendor.write_arguments(&out, &[&extra]));
    assert!(
        stderr.contains("which its signed manifest does not list"),
        "{stderr}"
    );

    let not_a_bundle = vendor.workspace.path().join("plain");
    std::fs::create_dir(&not_a_bundle).unwrap();
    let stderr = run_refused(&vendor.write_arguments(&out, &[&not_a_bundle]));
    assert!(stderr.contains("bundle.dsse.json"), "{stderr}");
    assert!(!out.exists());
}

/// SBOM-7: the same inputs give the same bytes; a changed timestamp changes
/// only the timestamp and the serial number.
#[test]
fn document_is_reproducible() {
    let vendor = Vendor::new();
    let model = vendor.model_bundle();
    let first = vendor.out_path("first.cdx.json");
    let second = vendor.out_path("second.cdx.json");
    run_ok(&vendor.write_arguments(&first, &[&model]));
    run_ok(&vendor.write_arguments(&second, &[&model]));
    assert_eq!(
        std::fs::read(&first).unwrap(),
        std::fs::read(&second).unwrap()
    );

    let later = vendor.out_path("later.cdx.json");
    let mut arguments = vendor.write_arguments(&later, &[&model]);
    let timestamp_index = arguments.iter().position(|a| a == "--timestamp").unwrap() + 1;
    arguments[timestamp_index] = "2026-11-04T08:30:00+03:00".to_string();
    run_ok(&arguments);
    let mut before = read_document(&first);
    let mut after = read_document(&later);
    assert_ne!(before["serialNumber"], after["serialNumber"]);
    assert_eq!(after["metadata"]["timestamp"], "2026-11-04T08:30:00+03:00");
    for document in [&mut before, &mut after] {
        document.as_object_mut().unwrap().remove("serialNumber");
        document["metadata"]
            .as_object_mut()
            .unwrap()
            .remove("timestamp");
    }
    assert_eq!(before, after);
    let serial = read_document(&first)["serialNumber"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(serial.starts_with("urn:uuid:"), "{serial}");
    assert_eq!(&serial[23..24], "5", "not a version 5 UUID: {serial}");
}

/// SBOM-8: the envelope verifies and refuses a changed document.
#[test]
fn envelope_verifies_the_exact_document() {
    let vendor = Vendor::new();
    let out = vendor.out_path("signed.cdx.json");
    run_ok(&vendor.write_arguments(&out, &[]));
    let envelope = vendor.out_path("signed.cdx.json.dsse.json");
    assert!(envelope.exists());
    let verify = [
        "verify",
        out.to_str().unwrap(),
        "--anchors",
        vendor.anchors_path.to_str().unwrap(),
    ]
    .map(str::to_string);
    let output = run_ok(&verify);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("verified urn:uuid:"), "{stdout}");
    assert!(
        stdout.contains("signed by vendor: anet release 2026.11.0"),
        "{stdout}"
    );

    let mut bytes = std::fs::read(&out).unwrap();
    let last = bytes.len() - 2;
    bytes[last] = b' ';
    std::fs::write(&out, &bytes).unwrap();
    let stderr = run_refused(&verify);
    assert!(stderr.contains("signs a different document"), "{stderr}");

    let other = Vendor::new();
    let verify_with_other = [
        "verify",
        out.to_str().unwrap(),
        "--anchors",
        other.anchors_path.to_str().unwrap(),
    ]
    .map(str::to_string);
    let stderr = run_refused(&verify_with_other);
    assert!(stderr.contains("does not verify"), "{stderr}");
}

/// SBOM-9: missing and malformed inputs leave no output.
#[test]
fn bad_inputs_are_refused_without_output() {
    let vendor = Vendor::new();
    let out = vendor.out_path("never.cdx.json");
    let base = vendor.write_arguments(&out, &[]);

    let without = |flag: &str| -> Vec<String> {
        let index = base.iter().position(|a| a == flag).unwrap();
        let mut arguments = base.clone();
        arguments.drain(index..index + 2);
        arguments
    };
    for flag in ["--target", "--release-version", "--timestamp", "--key"] {
        let stderr = run_refused(&without(flag));
        assert!(stderr.contains(&format!("{flag} is required")), "{stderr}");
    }

    let mut bad_time = base.clone();
    let index = bad_time.iter().position(|a| a == "--timestamp").unwrap() + 1;
    bad_time[index] = "yesterday".to_string();
    let stderr = run_refused(&bad_time);
    assert!(stderr.contains("is not RFC 3339"), "{stderr}");

    let mut bad_engine = base.clone();
    let index = bad_engine.iter().position(|a| a == "--engine").unwrap() + 1;
    bad_engine[index] = vendor.workspace.path().to_str().unwrap().to_string();
    let stderr = run_refused(&bad_engine);
    assert!(stderr.contains("cargo metadata failed"), "{stderr}");

    let mut bad_key = base.clone();
    let index = bad_key.iter().position(|a| a == "--key").unwrap() + 1;
    bad_key[index] = vendor.anchors_path.to_str().unwrap().to_string();
    run_refused(&bad_key);

    assert!(!out.exists());
    assert!(
        std::fs::read_dir(vendor.workspace.path())
            .unwrap()
            .all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp-")),
        "a temporary file was left behind"
    );
}

/// specs/0104 CFU-3 and specs/0106 CRL-5: the card runtime's externals, its
/// driver and firmware, and a CUDA release's runtime, cuBLAS and minimum
/// driver, in a document that still validates against the schema; and the
/// paired options refused alone.
#[test]
fn accelerator_and_cuda_requirements_are_listed() {
    let vendor = Vendor::new();
    let out = vendor.out_path("cuda.cdx.json");
    let lock = engine_dir().join("../accelerators/externals.lock");
    let mut arguments = vendor.write_arguments(&out, &[]);
    arguments.extend(
        [
            "--accelerators-lock",
            lock.to_str().unwrap(),
            "--accelerators-line",
            "npu-card-5",
            "--cuda-toolkit",
            "13.4.92",
            "--cuda-driver-minimum",
            "13.0",
        ]
        .map(str::to_string),
    );
    run_ok(&arguments);
    let document = read_document(&out);
    let errors: Vec<String> = schema_validator()
        .iter_errors(&document)
        .map(|error| error.to_string())
        .collect();
    assert!(errors.is_empty(), "schema errors: {errors:#?}");

    let cublas = component(&document, "anet-cuda:cublas@13.4.92");
    assert_eq!(cublas["type"], "library");
    assert_eq!(property(cublas, "anet:linked"), Some("static"));
    let driver = component(&document, "anet-cuda-driver@13.0");
    assert_eq!(driver["type"], "device-driver");
    assert_eq!(
        property(driver, "anet:required-version"),
        Some("minimum-cuda")
    );
    let firmware = document["components"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["type"] == "firmware")
        .expect("the card firmware is listed");
    assert_eq!(firmware["version"], "5");
    let engine = document["metadata"]["component"]["bom-ref"]
        .as_str()
        .unwrap();
    let engine_dependencies = dependencies_of(&document, engine);
    assert!(engine_dependencies.contains(&"anet-cuda-driver@13.0"));

    let mut alone = vendor.write_arguments(&vendor.out_path("alone.cdx.json"), &[]);
    alone.extend(["--cuda-toolkit", "13.4.92"].map(str::to_string));
    assert!(run_refused(&alone).contains("--cuda-driver-minimum"));
}
