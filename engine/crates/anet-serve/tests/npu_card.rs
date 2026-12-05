//! The NPU card worker behind decision tasks (specs/0088 NPC-3, NPC-4, NPC-8 to NPC-10). Every
//! test needs a cgroup directory delegated to the test's account with the memory and cpu
//! controllers enabled for its children, named by `ANET_TEST_NPU_CARD_CGROUP`, because each worker
//! is capped in a group of its own. The tests of the real worker also need
//! `ANET_TEST_NPU_CARD_WORKER` (the built `anet-npu-card`, its runtime library beside it) and
//! `ANET_TEST_NPU_CARD_MODEL` (a compiled model for that worker's runtime line); the machine has
//! no card, so the real worker's loads end in a refusal. The language-model test (specs/0092) also
//! needs `ANET_TEST_NPU_CARD_LANGUAGE_MODEL`, a compiled language model for runtime line 5. The test
//! of a worker that dies runs this test binary again as `stub_npu_card_worker`, speaking the real
//! protocol.
#![cfg(target_os = "linux")]

use anet_decide::errors::{InferError, LoadDecisionModelError};
use anet_decide::{DecisionModel, Device, NamedTensor, TensorValue};
use anet_serve::NpuCardConfig;
use anet_serve::npu_card::CardWorkers;
use anet_serve::worker::protocol::{Packet, WireFile};
use anet_test_support::{AccessFixture, private_directory};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair,
    SiteKey, TrustAnchor, TrustAnchors, VerifiedBundle, security_log,
};
use anet_worker_channel::transport::{inherited_channel, service_channel};
use anet_worker_protocol::{
    FromWorker, GenerationSettings, RefusalCode, StreamDescription, ToWorker, WORKER_PACKET_LIMITS,
    WORKER_PROTOCOL_VERSION,
};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

const CGROUP_VARIABLE: &str = "ANET_TEST_NPU_CARD_CGROUP";
const WORKER_VARIABLE: &str = "ANET_TEST_NPU_CARD_WORKER";
const MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_MODEL";
const LANGUAGE_MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_LANGUAGE_MODEL";
/// Optional: a vision-language model for runtime line 5 (specs/0096).
const VISION_MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_VISION_MODEL";
/// Optional: a speech-to-text model for runtime line 5 (specs/0097).
const SPEECH_MODEL_VARIABLE: &str = "ANET_TEST_NPU_CARD_SPEECH_MODEL";
const STUB_VARIABLE: &str = "ANET_NPU_CARD_STUB";
const NEEDS: &str =
    "needs ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_MODEL";
const ALLOWANCE: u64 = 512 << 20;

fn variable(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

// ---------------------------------------------------------------- the stub worker

/// The worker side of the protocol, run when the script of `stub_executable` starts this binary
/// with `ANET_NPU_CARD_STUB` set; otherwise a test that does nothing. It loads any model and
/// exits at the first inference, as a worker whose card or runtime fails would.
#[test]
fn stub_npu_card_worker() {
    if std::env::var_os(STUB_VARIABLE).is_none() {
        return;
    }
    let (mut reader, mut writer) = inherited_channel().unwrap();
    let mut reply = |request: u64, message: &FromWorker| {
        writer
            .send(&Packet::message(request, message, Vec::new()).unwrap(), &[])
            .unwrap();
    };
    loop {
        let received = reader.receive(&WORKER_PACKET_LIMITS).unwrap();
        let request = received.packet.request;
        match received.packet.parse::<ToWorker>().unwrap() {
            ToWorker::Hello { .. } => reply(
                request,
                &FromWorker::Started {
                    version: WORKER_PROTOCOL_VERSION,
                    runtime: "runtime line 4".to_string(),
                    devices: vec!["STUB".to_string()],
                    scan_failure: None,
                },
            ),
            ToWorker::Model { .. } => {
                let stream = |name: &str| StreamDescription {
                    name: name.to_string(),
                    shape: vec![2],
                    elements: 2,
                    native: "UINT8".to_string(),
                };
                reply(
                    request,
                    &FromWorker::Loaded {
                        compiled_for: vec!["STUB".to_string()],
                        device: "STUB".to_string(),
                        inputs: vec![stream("pixels")],
                        outputs: vec![stream("scores")],
                    },
                );
            }
            ToWorker::Infer { .. } => std::process::exit(3),
            ToWorker::LanguageModel { .. }
            | ToWorker::LanguageModelFiles { .. }
            | ToWorker::Generate { .. }
            | ToWorker::Count { .. }
            | ToWorker::Transcribe { .. } => reply(
                request,
                &FromWorker::Refused {
                    code: RefusalCode::UnsupportedModel,
                    message: "the stub runs decision models only".to_string(),
                },
            ),
            ToWorker::Shutdown => std::process::exit(0),
        }
    }
}

fn stub_executable(directory: &Path) -> PathBuf {
    let executable = directory.join("anet-npu-card");
    std::fs::write(
        &executable,
        format!(
            "#!/bin/sh\n{STUB_VARIABLE}=1 exec {} --exact stub_npu_card_worker --nocapture --test-threads 1\n",
            std::env::current_exe().unwrap().display()
        ),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
    executable
}

// ---------------------------------------------------------------- the site

/// A throwaway store, its log and its people, into which a test imports one decision bundle.
struct Site {
    workspace: tempfile::TempDir,
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
    store: ModelStore,
    access: AccessFixture,
    signer: SignerKeyPair,
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let store_root = workspace.path().join("store");
        let log_directory = workspace.path().join("log");
        let access_directory = workspace.path().join("access");
        for directory in [&store_root, &log_directory, &access_directory] {
            private_directory(directory);
        }
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let access = AccessFixture::create(
            &access_directory,
            Arc::clone(&log),
            SiteKey::from_bytes([5; 32]),
        );
        let signer = SignerKeyPair::generate().unwrap();
        let anchor = TrustAnchor::new(
            "vendor",
            signer.public_keys().unwrap(),
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .unwrap();
        let store = ModelStore::new(
            &store_root,
            TrustAnchors::new(vec![anchor]).unwrap(),
            Arc::clone(&log),
            Arc::clone(&access.control),
        )
        .unwrap();
        Self {
            workspace,
            log_directory,
            log,
            store,
            access,
            signer,
        }
    }

    fn import(&self, bytes: &[u8]) -> VerifiedBundle {
        let source = self
            .workspace
            .path()
            .join(format!("source-{}", Sha256Digest::of_bytes(bytes)));
        std::fs::create_dir(&source).unwrap();
        std::fs::write(source.join("model.hef"), bytes).unwrap();
        sign_bundle_directory(
            &source,
            &BundleSpec {
                role: ModelRole::new("image-class").unwrap(),
                kind: BundleKind::Base,
                version: 7,
                base_bundle: None,
                entry: "model.hef".to_string(),
            },
            &self.signer,
        )
        .unwrap();
        let digest = self.store.import(&self.access.engineer, &source).unwrap();
        self.store.verified_bundle(digest).unwrap()
    }

    fn load(
        &self,
        workers: &CardWorkers,
        bundle: VerifiedBundle,
    ) -> Result<DecisionModel, LoadDecisionModelError> {
        DecisionModel::load_elsewhere(
            &self.access.product,
            workers,
            bundle,
            ALLOWANCE,
            Device::NpuCard,
            &anet_host::EngineBudget::new(4 << 30, std::num::NonZeroU32::MIN).unwrap(),
        )
    }

    fn events_named(&self, name: &str) -> Vec<serde_json::Value> {
        let head = self.log.head().unwrap();
        let mut exported = Vec::new();
        security_log::export_records(&self.log_directory, 1, head.seq, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
            .filter(|record| record["event"] == name)
            .collect()
    }
}

fn workers(executable: PathBuf) -> CardWorkers {
    CardWorkers::new(NpuCardConfig {
        executable,
        cgroup_directory: variable(CGROUP_VARIABLE),
    })
    .expect("the card worker is configured")
}

fn refusal(error: LoadDecisionModelError) -> (String, String) {
    match error {
        LoadDecisionModelError::RefusedElsewhere { code, message } => (code, message),
        other => panic!("a refusal of the card worker was expected, not: {other}"),
    }
}

// ---------------------------------------------------------------- the real worker

/// NPC-4, NPC-8 and NPC-9: the worker reads the compiled model from the sealed copy, finds no
/// card, and the refused load is recorded with the device and the worker as its runtime.
#[test]
#[ignore = "needs ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_MODEL"]
fn a_compiled_model_without_a_card_is_refused_and_recorded() {
    let site = Site::new();
    let model = std::fs::read(variable(MODEL_VARIABLE)).expect(NEEDS);
    let bundle = site.import(&model);
    let digest = bundle.digest();
    let (code, message) = refusal(
        site.load(&workers(variable(WORKER_VARIABLE)), bundle)
            .expect_err("no card is present"),
    );
    assert_eq!(code, RefusalCode::NoCard.as_str(), "{message}");
    assert!(message.contains("compiled for"), "{message}");
    let refused = site.events_named("model_load_refused");
    let record = refused.last().expect("the refused load is recorded");
    let text = record.to_string();
    assert!(text.contains(&digest.to_string()), "{text}");
    assert!(text.contains("npu-card"), "{text}");
    assert!(text.contains("no-card"), "{text}");
}

/// NPC-4: bytes that do not parse are refused as such, before any card is asked.
#[test]
#[ignore = "needs ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_MODEL"]
fn bytes_that_are_not_a_compiled_model_are_refused() {
    let site = Site::new();
    let bundle = site.import(&[0x5a; 4096]);
    let (code, message) = refusal(
        site.load(&workers(variable(WORKER_VARIABLE)), bundle)
            .expect_err("not a compiled model"),
    );
    assert_eq!(code, RefusalCode::NotACompiledModel.as_str(), "{message}");
}

/// NPC-3: the worker takes no file that could still change, and no file whose size differs from
/// what the service named.
#[test]
#[ignore = "needs ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_MODEL"]
fn the_worker_takes_only_a_sealed_file_of_the_named_size() {
    let model = std::fs::read(variable(MODEL_VARIABLE)).expect(NEEDS);
    let mut worker = RawWorker::start();
    assert!(worker.cards.is_empty());
    let model_message = |bytes: usize| ToWorker::Model {
        name: "model.hef".to_string(),
        bytes: bytes as u64,
        file: WireFile::Descriptor { index: 0 },
    };

    let plain = tempfile::tempfile().unwrap();
    std::io::Write::write_all(&mut &plain, &model).unwrap();
    let plain = OwnedFd::from(plain);
    let answer = worker.ask(&model_message(model.len()), Some(&plain));
    assert!(
        matches!(
            &answer,
            FromWorker::Refused {
                code: RefusalCode::NotSealed,
                ..
            }
        ),
        "{answer:?}"
    );

    let sealed = sealed_copy(&model);
    let answer = worker.ask(&model_message(model.len() + 1), Some(&sealed));
    assert!(
        matches!(&answer, FromWorker::Refused { code: RefusalCode::NotSealed, message } if message.contains("bytes")),
        "{answer:?}"
    );

    let answer = worker.ask(&model_message(model.len()), Some(&sealed));
    assert!(
        matches!(
            &answer,
            FromWorker::Refused {
                code: RefusalCode::NoCard,
                ..
            }
        ),
        "{answer:?}"
    );
    worker.shut_down();
}

/// specs/0092 CLM-4 and CLM-5: an answer before a model is out of order; a decision model or junk
/// handed as a language model is not a compiled language model; the real language model is read
/// from sealed memory, its tokenizer and configuration named, and refused for want of a card. A
/// worker built for runtime line 4 runs no language models.
#[test]
#[ignore = "needs ANET_TEST_NPU_CARD_WORKER, ANET_TEST_NPU_CARD_MODEL and ANET_TEST_NPU_CARD_LANGUAGE_MODEL"]
fn a_language_model_without_a_card_is_read_then_refused() {
    let language_model = std::fs::read(variable(LANGUAGE_MODEL_VARIABLE)).expect(NEEDS);
    let decision_model = std::fs::read(variable(MODEL_VARIABLE)).expect(NEEDS);
    let mut worker = RawWorker::start();
    let language_message = |bytes: usize| ToWorker::LanguageModel {
        name: "model.hef".to_string(),
        bytes: bytes as u64,
        file: WireFile::Descriptor { index: 0 },
    };
    let generate = ToWorker::Generate {
        owner: "vendor-product\n1".to_string(),
        messages: vec![r#"{"role":"user","content":"Name one pump."}"#.to_string()],
        template_settings: Default::default(),
        tools: Vec::new(),
        settings: GenerationSettings {
            max_tokens: 16,
            temperature: 0.0,
            top_p: Some(1.0),
            top_k: Some(1),
            seed: None,
        },
        json_schema: None,
    };
    let answer = worker.ask(&generate, None);
    assert!(
        matches!(
            &answer,
            FromWorker::Refused {
                code: RefusalCode::OutOfOrder,
                ..
            }
        ),
        "{answer:?}"
    );
    let sealed = sealed_copy(&language_model);
    let answer = worker.ask(&language_message(language_model.len()), Some(&sealed));
    if worker.runtime == "runtime line 4" {
        assert!(
            matches!(
                &answer,
                FromWorker::Refused {
                    code: RefusalCode::UnsupportedModel,
                    ..
                }
            ),
            "{answer:?}"
        );
        worker.shut_down();
        return;
    }
    let FromWorker::Refused {
        code: RefusalCode::NoCard,
        message,
    } = &answer
    else {
        panic!("a language model with no card is refused no-card: {answer:?}");
    };
    assert!(message.contains("tokenizer.json"), "{message}");
    assert!(message.contains("-config.json"), "{message}");
    assert!(message.contains("(a language model"), "{message}");
    drop(sealed);
    drop(language_model);
    // specs/0096 CVL-2: a vision-language model is recognised from its own configuration.
    if let Some(vision) = std::env::var_os(VISION_MODEL_VARIABLE) {
        let mut file = std::fs::File::open(vision).expect("the vision-language model opens");
        let size = file.metadata().unwrap().len() as usize;
        let sealed = sealed_copy_from(&mut file);
        let answer = worker.ask(&language_message(size), Some(&sealed));
        let FromWorker::Refused {
            code: RefusalCode::NoCard,
            message,
        } = &answer
        else {
            panic!("a vision-language model with no card is refused no-card: {answer:?}");
        };
        assert!(message.contains("(a vision-language model"), "{message}");
    }
    // specs/0097 CST-2: a speech-to-text model is recognised from its own configuration.
    if let Some(speech) = std::env::var_os(SPEECH_MODEL_VARIABLE) {
        let mut file = std::fs::File::open(speech).expect("the speech model opens");
        let size = file.metadata().unwrap().len() as usize;
        let sealed = sealed_copy_from(&mut file);
        let answer = worker.ask(&language_message(size), Some(&sealed));
        let FromWorker::Refused {
            code: RefusalCode::NoCard,
            message,
        } = &answer
        else {
            panic!("a speech model with no card is refused no-card: {answer:?}");
        };
        assert!(message.contains("(a speech-to-text model"), "{message}");
    }
    for (what, bytes) in [
        ("a decision model", decision_model.as_slice()),
        ("junk", &[0x5a_u8; 4096][..]),
    ] {
        let sealed = sealed_copy(bytes);
        let answer = worker.ask(&language_message(bytes.len()), Some(&sealed));
        assert!(
            matches!(
                &answer,
                FromWorker::Refused {
                    code: RefusalCode::NotACompiledModel,
                    ..
                }
            ),
            "{what}: {answer:?}"
        );
    }
    worker.shut_down();
}

/// The real worker started as the service starts it, asked over the channel directly.
struct RawWorker {
    reader: anet_worker_channel::transport::ChannelReader,
    writer: anet_worker_channel::transport::ChannelWriter,
    child: std::process::Child,
    next_request: u64,
    runtime: String,
    cards: Vec<String>,
}

impl RawWorker {
    fn start() -> Self {
        let (reader, writer, worker_end) = service_channel().unwrap();
        let child = Command::new(variable(WORKER_VARIABLE))
            .env_clear()
            .env("ANET_ACCEL_RT_LOGGER_PATH", "NONE")
            .current_dir("/")
            .stdin(Stdio::from(worker_end))
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let mut worker = Self {
            reader,
            writer,
            child,
            next_request: 1,
            runtime: String::new(),
            cards: Vec::new(),
        };
        match worker.ask(
            &ToWorker::Hello {
                version: WORKER_PROTOCOL_VERSION,
            },
            None,
        ) {
            FromWorker::Started {
                runtime, devices, ..
            } => {
                worker.runtime = runtime;
                worker.cards = devices;
            }
            other => panic!("the worker answered its greeting with {other:?}"),
        }
        worker
    }

    fn ask(&mut self, message: &ToWorker, file: Option<&OwnedFd>) -> FromWorker {
        let request = self.next_request;
        self.next_request += 1;
        let descriptors: Vec<_> = file.iter().map(|file| file.as_fd()).collect();
        self.writer
            .send(
                &Packet::message(request, message, Vec::new()).unwrap(),
                &descriptors,
            )
            .unwrap();
        let received = match self.reader.receive(&WORKER_PACKET_LIMITS) {
            Ok(received) => received,
            Err(error) => panic!(
                "the worker gave no answer ({error}) and ended with {:?}",
                self.child.wait()
            ),
        };
        assert_eq!(received.packet.request, request);
        received.packet.parse().unwrap()
    }

    fn shut_down(mut self) {
        self.writer
            .send(
                &Packet::message(self.next_request, &ToWorker::Shutdown, Vec::new()).unwrap(),
                &[],
            )
            .unwrap();
        assert!(self.child.wait().unwrap().success());
    }
}

/// An in-memory file holding `bytes`, carrying every seal.
fn sealed_copy(bytes: &[u8]) -> OwnedFd {
    sealed_copy_from(&mut &bytes[..])
}

/// A sealed copy filled from `source` without holding it in memory first (a model of gigabytes).
fn sealed_copy_from(source: &mut dyn std::io::Read) -> OwnedFd {
    // SAFETY: memfd_create with a NUL-terminated name; the descriptor is owned below.
    let raw = unsafe {
        libc::memfd_create(
            c"sealed-model".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    assert!(raw >= 0, "{}", std::io::Error::last_os_error());
    // SAFETY: memfd_create returned a new descriptor that nothing else owns.
    let file = unsafe { OwnedFd::from_raw_fd(raw) };
    std::io::copy(source, &mut std::fs::File::from(file.try_clone().unwrap())).unwrap();
    let seals = libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
    // SAFETY: F_ADD_SEALS on the descriptor this test owns.
    assert_eq!(
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) },
        0
    );
    file
}

// ---------------------------------------------------------------- a worker that dies

/// NPC-10: a worker that exits during an inference fails that decision and every later one, with
/// the worker named, and the task's model loads again afterwards.
#[test]
#[ignore = "needs ANET_TEST_NPU_CARD_CGROUP"]
fn a_worker_that_dies_fails_its_decisions_and_the_model_loads_again() {
    let site = Site::new();
    let scripts = anet_test_support::private_temp_dir();
    let workers = workers(stub_executable(scripts.path()));
    let input = || {
        vec![NamedTensor {
            name: "pixels".to_string(),
            shape: vec![2],
            value: TensorValue::F32(vec![0.5, 1.5]),
        }]
    };
    let digest = site.import(b"any model for the stub").digest();
    let model = site
        .load(&workers, site.store.verified_bundle(digest).unwrap())
        .expect("the stub loads the model");
    let error = model.infer(&input()).expect_err("the worker exits");
    assert!(
        matches!(&error, InferError::FailedElsewhere(message) if message.contains("NPU card worker")),
        "{error}"
    );
    let error = model.infer(&input()).expect_err("the worker is gone");
    assert!(
        matches!(&error, InferError::FailedElsewhere(message) if message.contains("loaded again")),
        "{error}"
    );
    drop(model);
    let model = site
        .load(&workers, site.store.verified_bundle(digest).unwrap())
        .expect("the task's model loads again");
    drop(model);
    assert_eq!(site.events_named("model_loaded").len(), 2);
}
