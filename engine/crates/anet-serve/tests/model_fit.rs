//! `POST /v1/models/fit` (specs/0191, MSR-13): whether a model fits, judged
//! from its headers before the rest of it is downloaded. Needs `TEST_MODEL`,
//! and `TEST_SPLIT_MODEL_DIR` for the split model.

mod common;

use anet_test_support::projectors::SmallProjector;
use anet_test_support::{PERSON_PASSWORD, SIGNED_MODEL_NAME, SignedModelSite as Site};
use antinet::{Client, ConnectOptions, FileHeader, ModelQuestion};
use common::Running;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const LARGE_BUDGET: u64 = 16 << 30;
/// Less than the test model's weights take.
const SMALL_BUDGET: u64 = 512 << 20;

async fn signed_in(site: &Site, person: &str) -> Client {
    let options = ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut client = Client::connect(&options).await.unwrap();
    client.login(person, PERSON_PASSWORD).await.unwrap();
    client
}

fn header_of(path: &Path) -> FileHeader {
    let header = anet_gguf::read(path).unwrap();
    let [file] = header.files.as_slice() else {
        panic!("{} is one file", path.display());
    };
    assert!((file.bytes().len() as u64) < file.file_bytes());
    FileHeader {
        bytes: file.bytes().to_vec(),
        file_bytes: file.file_bytes(),
    }
}

fn new_model(files: Vec<FileHeader>) -> ModelQuestion {
    ModelQuestion {
        name: "not-stored-yet".to_string(),
        files,
        ..ModelQuestion::default()
    }
}

async fn judged(site: &Site, question: &ModelQuestion) -> Value {
    signed_in(site, "engineer")
        .await
        .judge_model(question)
        .await
        .unwrap()
}

const FITS: fn() -> Value = || json!({ "fits": true, "reason": null });

#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_judged_from_its_header_alone() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let question = new_model(vec![header_of(&site.model_path)]);
    let answer = judged(&site, &question).await;
    assert_eq!(answer, json!({ "model": FITS(), "companion": null }));
    running.stop().await;

    let running = Running::start(common::config(&site, SMALL_BUDGET)).await;
    let answer = judged(&site, &question).await;
    assert_eq!(answer["model"]["fits"], false);
    let reason = answer["model"]["reason"].as_str().unwrap();
    assert!(reason.contains("MiB"), "{reason}");
    assert_eq!(answer["companion"], Value::Null);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_split_model_is_judged_from_the_headers_of_all_its_files() {
    let folder = PathBuf::from(
        std::env::var_os("TEST_SPLIT_MODEL_DIR").expect("TEST_SPLIT_MODEL_DIR names a folder"),
    );
    let mut parts: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ending| ending == "gguf"))
        .collect();
    parts.sort();
    assert!(parts.len() > 1);
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let headers: Vec<FileHeader> = parts.iter().map(|path| header_of(path)).collect();
    let answer = judged(&site, &new_model(headers.clone())).await;
    assert_eq!(answer["model"], FITS());

    let incomplete = signed_in(&site, "engineer")
        .await
        .judge_model(&new_model(headers[1..].to_vec()))
        .await
        .unwrap_err();
    assert!(
        incomplete.to_string().contains("the model's headers"),
        "{incomplete}"
    );
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_companion_is_judged_beside_a_model_the_store_holds() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let stored = || ModelQuestion {
        name: SIGNED_MODEL_NAME.to_string(),
        ..ModelQuestion::default()
    };
    let beside = |projector: SmallProjector| ModelQuestion {
        projector: Some(FileHeader {
            bytes: projector.header_bytes(),
            file_bytes: projector.file_bytes(),
        }),
        ..stored()
    };
    let opens = || common::small_projector(&site);
    let answer = judged(&site, &beside(opens())).await;
    assert_eq!(answer, json!({ "model": FITS(), "companion": FITS() }));

    // specs/0203, PRJ-1: one of a type in the list that the runtime refuses.
    let wider = SmallProjector::plain(common::embedding_width(&site) + 8, 64, 2);
    for (refused, reason) in [
        (opens().without_tensor("mm.0.bias"), "mm.0.bias"),
        (wider, "mismatch between text model"),
        (opens().with_type("a-later-type"), "a-later-type"),
    ] {
        let answer = judged(&site, &beside(refused)).await;
        assert_eq!(answer["model"], FITS());
        let companion = &answer["companion"];
        assert_eq!(companion["fits"], false, "{answer}");
        assert_eq!(companion["opens"], false, "{answer}");
        assert!(
            companion["reason"].as_str().unwrap().contains(reason),
            "{answer}"
        );
    }

    // The model itself is a drafter the site may hold, but no faster one, so
    // the answer is a decision either way and never an error.
    let answer = judged(
        &site,
        &ModelQuestion {
            drafter: Some(header_of(&site.model_path)),
            ..stored()
        },
    )
    .await;
    assert_eq!(answer["model"], FITS());
    assert!(answer["companion"]["fits"].is_boolean(), "{answer}");
    running.stop().await;
}

/// The service reads headers for nobody who may not store a model, and
/// answers what is no header with a refusal.
#[tokio::test(flavor = "multi_thread")]
async fn a_question_nobody_may_ask_or_that_makes_no_sense_is_refused() {
    let site = Site::prepare(|_| {});
    let running = Running::start(common::config(&site, LARGE_BUDGET)).await;
    let question = new_model(vec![header_of(&site.model_path)]);
    let refused = signed_in(&site, "operator")
        .await
        .judge_model(&question)
        .await
        .unwrap_err();
    assert!(refused.to_string().contains("403"), "{refused}");

    let broken = |change: fn(&mut ModelQuestion)| {
        let mut question = question.clone();
        change(&mut question);
        question
    };
    let cases = [
        (
            broken(|question| question.files[0].bytes.truncate(4_096)),
            "not a GGUF file's",
        ),
        (
            broken(|question| {
                question.files.clear();
                question.name = "unknown-model".to_string();
            }),
            "unknown-model",
        ),
        (
            broken(|question| {
                question.drafter = Some(question.files[0].clone());
                question.projector = Some(question.files[0].clone());
            }),
            "not both",
        ),
    ];
    for (question, expected) in cases {
        let refused = signed_in(&site, "engineer")
            .await
            .judge_model(&question)
            .await
            .unwrap_err();
        assert!(refused.to_string().contains(expected), "{refused}");
    }
    running.stop().await;
}
