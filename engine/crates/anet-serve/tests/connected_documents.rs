//! The documents of a connected folder as the service reads them: ahead of any question, kept in
//! memory only, counted for the person and written to the log without a name (specs/0200,
//! FIL-11 to FIL-13 and FIL-16). The reader process is played by a shell that answers in the
//! agreed form; the real one is tested in `anet-connections`. Needs `TEST_MODEL`.
#![cfg(target_os = "macos")]

mod common;

use anet_connections::HelperProgram;
use anet_serve::ConnectionsConfig;
use common::connected_site::{CONTEXT, Lab, chat, no_helpers};
use common::events_named;
use common::scripted_engine::Written;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const TWO_PAGES: &str = r#"printf 'anet document reader 1\n{"Ok":{"pages":["Address: 4 Rose Street.","The deposit is 900."],"pages_not_read":[],"has_lost_a_part":false}}'"#;
const LOCKED: &str = r#"printf 'anet document reader 1\n{"Err":"locked"}'"#;
const PDF: &[u8] = b"%PDF-1.7\nwhat stands here is never parsed by the shell\n";

async fn lab_whose_reader_runs(script: &str) -> Lab {
    let reader = HelperProgram {
        executable: "/bin/bash".into(),
        arguments: vec!["-c".into(), script.into()],
    };
    let helpers = ConnectionsConfig {
        document_reader: reader,
        ..no_helpers()
    };
    Lab::with_helpers(Some(true), CONTEXT, helpers).await
}

/// The documents of a connection as `anet connections` gets them, once the look at them is over.
async fn documents_once_looked_at(lab: &Lab, name: &str, time: Duration) -> Value {
    let started = Instant::now();
    loop {
        let mut admin = lab.running.connect().await;
        admin.login("configure-admin").await;
        let (status, listed) = admin.request("GET", "/v1/connections", None).await;
        assert_eq!(status, 200, "{listed}");
        let notes = listed["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|connection| connection["name"] == name)
            .unwrap()
            .clone();
        if notes["documents"]["waiting"] == 0 {
            return notes["documents"].clone();
        }
        assert!(
            started.elapsed() < time,
            "the documents were not looked at in {time:?}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn holds(folder: &std::path::Path, text: &[u8]) -> bool {
    std::fs::read_dir(folder).unwrap().flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            return holds(&path, text);
        }
        std::fs::read(&path).is_ok_and(|bytes| bytes.windows(text.len()).any(|part| part == text))
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn an_answer_reads_a_document_and_its_evidence_names_the_pages() {
    let lab = lab_whose_reader_runs(TWO_PAGES).await;
    std::fs::write(lab.folder().join("lease.pdf"), PDF).unwrap();
    lab.write("note.txt", "A note.\n");
    let wanted = json!({ "path": lab.folder(), "users": ["operator"] });
    let (status, connected) = lab.manage("PUT", "notes", Some(wanted)).await;
    assert_eq!(status, 200, "{connected}");
    assert_eq!(connected["files"]["documents"], 1);
    assert_eq!(connected["files"]["text"], 1);
    assert_eq!(connected["files"]["other"], 0);

    let documents = documents_once_looked_at(&lab, "notes", Duration::from_secs(30)).await;
    assert_eq!(documents["read"], 1, "{documents}");
    assert_eq!(documents["waiting"], 0);
    assert_eq!(documents["left_out"], json!({}));

    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![Written::Call("notes_read", json!({ "file": "lease.pdf" }))],
        vec![Written::Text("It is 900.")],
    ]);
    let (status, answer) = operator
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat("What is the deposit?")),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    let read = &answer["evidence"][0];
    assert!(read.get("error").is_none(), "{read}");
    assert_eq!(
        read["sources"],
        json!([{
            "kind": "file_lines",
            "file": "lease.pdf",
            "first_line": 1,
            "last_line": 2,
            "first_page": 1,
            "last_page": 2
        }])
    );
    let prompts = lab.engine.tool_prompts();
    let result = prompts[1].messages[2]["content"].as_str().unwrap();
    assert!(result.contains("The deposit is 900."), "{result}");

    // The text is in the service's memory and nowhere on the site's disk.
    assert!(!holds(lab.site.workspace.path(), b"deposit is 900"));
    assert!(events_named(&lab.site, &lab.running.log, "documents_left_out").is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn documents_left_out_are_counted_said_and_logged_without_their_names() {
    let lab = lab_whose_reader_runs(LOCKED).await;
    std::fs::write(lab.folder().join("secret-plan.pdf"), PDF).unwrap();
    std::fs::write(lab.folder().join("payroll.pdf"), PDF).unwrap();
    lab.write("note.txt", "The plan is in the other files.\n");
    lab.connect_notes().await;

    let documents = documents_once_looked_at(&lab, "notes", Duration::from_secs(30)).await;
    assert_eq!(documents["read"], 0, "{documents}");
    assert_eq!(documents["left_out"], json!({ "locked": 2 }));

    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![Written::Call("notes_search", json!({ "query": "plan" }))],
        vec![Written::Text("The files are locked.")],
    ]);
    let (status, answer) = operator
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat("What is the plan?")),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts[1].messages[2]["content"].as_str().unwrap();
    assert!(
        result.contains("2 documents were left out: each is locked with a password."),
        "{result}"
    );

    let left_out = events_named(&lab.site, &lab.running.log, "documents_left_out");
    let counted: u64 = left_out
        .iter()
        .map(|record| {
            assert_eq!(record["fields"]["connection"], "notes", "{record}");
            assert_eq!(record["fields"]["kind"], "pdf");
            assert_eq!(record["fields"]["reason"], "locked");
            record["fields"]["count"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        })
        .sum();
    assert_eq!(counted, 2, "{left_out:?}");
    let whole_log = serde_json::to_string(&common::records(&lab.site, &lab.running.log)).unwrap();
    assert!(!whole_log.contains("secret-plan") && !whole_log.contains("payroll"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_question_does_not_wait_for_a_folder_of_documents_to_be_read() {
    const DOCUMENTS: usize = 500;
    // The shell may start no other program, so it counts to take its time.
    let slow = format!("for (( i = 0; i < 2000; i++ )); do :; done; {TWO_PAGES}");
    let lab = lab_whose_reader_runs(&slow).await;
    for number in 0..DOCUMENTS {
        std::fs::write(lab.folder().join(format!("report-{number:03}.pdf")), PDF).unwrap();
    }
    lab.write("note.txt", "The deposit is in the reports.\n");
    let wanted = json!({ "path": lab.folder(), "users": ["operator"] });
    let (status, connected) = lab.manage("PUT", "notes", Some(wanted)).await;
    assert_eq!(status, 200, "{connected}");
    assert_eq!(connected["files"]["documents"], DOCUMENTS);

    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![Written::Call("notes_search", json!({ "query": "deposit" }))],
        vec![Written::Text("Some reports are not read yet.")],
    ]);
    let asked = Instant::now();
    let (status, answer) = operator
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat("What is the deposit?")),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    assert!(
        asked.elapsed() < Duration::from_secs(20),
        "{:?}",
        asked.elapsed()
    );
    let prompts = lab.engine.tool_prompts();
    let result = prompts[1].messages[2]["content"].as_str().unwrap();
    assert!(
        result.contains("documents are not read yet and were not searched"),
        "{result}"
    );

    let documents = documents_once_looked_at(&lab, "notes", Duration::from_secs(300)).await;
    assert_eq!(documents["read"], DOCUMENTS, "{documents}");
    assert_eq!(documents["waiting"], 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_removed_connection_is_read_no_further_and_keeps_nobody_waiting() {
    // Far longer for all of them than this test waits for the other connection.
    let slow = format!("for (( i = 0; i < 100000; i++ )); do :; done; {TWO_PAGES}");
    let lab = lab_whose_reader_runs(&slow).await;
    for number in 0..1000 {
        std::fs::write(lab.folder().join(format!("report-{number:04}.pdf")), PDF).unwrap();
    }
    lab.connect_notes().await;
    let (status, removed) = lab.manage("DELETE", "notes", None).await;
    assert_eq!(status, 200, "{removed}");

    let letters = lab.place.path().join("letters");
    std::fs::create_dir(&letters).unwrap();
    std::fs::write(letters.join("letter.pdf"), PDF).unwrap();
    lab.connect("letters", letters).await;
    let documents = documents_once_looked_at(&lab, "letters", Duration::from_secs(30)).await;
    assert_eq!(documents["read"], 1, "{documents}");
}
