//! specs/0192, FAM-11: a model the runtime does not know or cannot set up
//! from its header is refused before it is downloaded, and before it is
//! signed or stored, with its architecture and the runtime's reason. Needs
//! `TEST_MODEL`, a real model's file: the service measures here in the
//! test's own process, so a file the runtime aborts on, as it does on the
//! small Qwen3 of `anet-families`, ends this program. `anet serve` measures
//! in a process of its own and goes on.

mod common;

use anet_test_support::{PERSON_PASSWORD, SignedModelSite as Site, write_gguf_header};
use antinet::{Client, ConnectOptions, FileHeader, ModelImport, ModelQuestion};
use common::Running;
use serde_json::Value;
use std::path::{Path, PathBuf};

const LARGE_BUDGET: u64 = 16 << 30;
const UNKNOWN: &str = "no-such-layout";
const NEWER_MAY_KNOW_IT: &str = "A newer anet may know it";
/// The alignment a GGUF file has unless it names another.
const ALIGNMENT: usize = 32;

async fn engineer(site: &Site) -> Client {
    let options = ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut client = Client::connect(&options).await.unwrap();
    client.login("engineer", PERSON_PASSWORD).await.unwrap();
    client
}

/// A file of an architecture the runtime does not know, which holds its
/// header and nothing else.
fn unknown_model(folder: &Path) -> PathBuf {
    let file = folder.join("unknown.gguf");
    write_gguf_header(
        &file,
        UNKNOWN,
        &[
            ("no-such-layout.context_length", 4_096),
            ("no-such-layout.block_count", 2),
            ("no-such-layout.embedding_length", 64),
            ("no-such-layout.vocab_size", 300),
        ],
    );
    file
}

/// The import of a file of which the request says nothing but its name.
fn plain_import(model: PathBuf, name: &str) -> ModelImport {
    ModelImport {
        model,
        parts: Vec::new(),
        name: name.to_string(),
        version: Some(1),
        role: None,
        projector: None,
        drafter: None,
        for_board: false,
        ports: None,
        source: None,
    }
}

/// The test model with the name of its chat template changed, so that its
/// file has none.
fn model_without_template(site: &Site, folder: &Path) -> PathBuf {
    const KEY: &[u8] = b"tokenizer.chat_template";
    let mut model = std::fs::read(&site.model_path).unwrap();
    let place = model
        .windows(KEY.len())
        .position(|bytes| bytes == KEY)
        .expect("the test model has a chat template");
    model[place + KEY.len() - 1] = b'X';
    let file = folder.join("no-template.gguf");
    std::fs::write(&file, model).unwrap();
    file
}

/// The header of the test model without its last tensor, as a file that
/// lost one would show it: the count is one lower and the entry is gone.
fn header_with_a_tensor_missing(model: &Path) -> (FileHeader, String) {
    let header = anet_gguf::read(model).unwrap();
    let [file] = header.files.as_slice() else {
        panic!("{} is one file", model.display());
    };
    let missing = header.tensors.last().expect("a tensor").name.clone();
    let mut entry = (missing.len() as u64).to_le_bytes().to_vec();
    entry.extend_from_slice(missing.as_bytes());
    let bytes = file.bytes();
    let entry_starts = bytes
        .windows(entry.len())
        .rposition(|window| window == entry.as_slice())
        .expect("the last tensor's entry");
    let mut shorter = bytes[..entry_starts].to_vec();
    shorter.resize(shorter.len().next_multiple_of(ALIGNMENT), 0);
    const COUNT_AT: usize = 8;
    let count = u64::from_le_bytes(shorter[COUNT_AT..COUNT_AT + 8].try_into().unwrap());
    shorter[COUNT_AT..COUNT_AT + 8].copy_from_slice(&(count - 1).to_le_bytes());
    let sent = FileHeader {
        bytes: shorter,
        file_bytes: file.file_bytes(),
    };
    (sent, missing)
}

async fn judged(site: &Site, files: Vec<FileHeader>) -> Value {
    let question = ModelQuestion {
        name: "not-stored-yet".to_string(),
        files,
        ..ModelQuestion::default()
    };
    engineer(site).await.judge_model(&question).await.unwrap()
}

fn architecture_of(model: &Path) -> String {
    let header = anet_gguf::read(model).unwrap();
    header
        .string("general.architecture")
        .unwrap()
        .expect("an architecture")
        .to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_the_runtime_cannot_set_up_is_refused_before_its_download() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());

    let unknown = std::fs::read(unknown_model(folder.path())).unwrap();
    let sent = FileHeader {
        file_bytes: unknown.len() as u64,
        bytes: unknown,
    };
    let answer = judged(&site, vec![sent]).await;
    assert_eq!(answer["model"]["fits"], false, "{answer}");
    let reason = answer["model"]["reason"].as_str().unwrap();
    assert!(
        reason.contains(&format!("whose architecture is {UNKNOWN}"))
            && reason.contains("unknown model architecture")
            && reason.ends_with(NEWER_MAY_KNOW_IT),
        "{reason}"
    );

    let (sent, missing) = header_with_a_tensor_missing(&site.model_path);
    let answer = judged(&site, vec![sent]).await;
    assert_eq!(answer["model"]["fits"], false, "{answer}");
    let reason = answer["model"]["reason"].as_str().unwrap();
    println!("a tensor missing ({missing}): {reason}");
    assert!(
        reason.contains(&format!(
            "whose architecture is {}",
            architecture_of(&site.model_path)
        )) && reason.ends_with(NEWER_MAY_KNOW_IT),
        "{reason}"
    );
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_the_runtime_cannot_set_up_is_neither_signed_nor_stored() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let mut client = engineer(&site).await;
    let held_before = client.models().await.unwrap().len();
    let refused = client
        .import_model(&plain_import(unknown_model(folder.path()), "unknown-model"))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains(&format!("whose architecture is {UNKNOWN}"))
            && refused.contains(NEWER_MAY_KNOW_IT),
        "{refused}"
    );
    assert_eq!(client.models().await.unwrap().len(), held_before);
    let staged = match std::fs::read_dir(site.store_root.join("imports")) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        listing => listing.unwrap().count(),
    };
    assert_eq!(staged, 0, "something of the refused model was kept");

    // The same file the store already holds is taken, since the runtime
    // sets it up.
    let taken = client
        .import_model(&plain_import(site.model_path.clone(), "second-copy"))
        .await
        .unwrap();
    assert_eq!(taken["name"], "second-copy", "{taken}");
    running.stop().await;
}

/// A model that can only complete a text is set up like any other.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_without_a_chat_template_is_imported() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let mut client = engineer(&site).await;
    let file = model_without_template(&site, folder.path());
    let taken = client
        .import_model(&plain_import(file, "no-template"))
        .await
        .unwrap();
    assert_eq!(taken["name"], "no-template", "{taken}");
    running.stop().await;
}
