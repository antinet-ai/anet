use super::*;
use crate::compare::deep_at_once::END_OF_THE_REPORT;
use crate::compare::stub_engine::start_stub_engine;

fn planned(name: &str, start: String, target: &Target) -> PlannedEngine {
    let target = match target {
        Target::Loopback(address) => format!("tcp:{address}"),
        Target::LocalSocket(path) => format!("unix:{}", path.display()),
    };
    PlannedEngine {
        name: name.to_string(),
        version: "1".to_string(),
        revision: "r".to_string(),
        runtime: "stub".to_string(),
        gpu: "none".to_string(),
        start,
        target: Some(target),
        target_file: None,
        ready_marker: None,
        request_model: "stub".to_string(),
        no_thinking_fields: serde_json::Map::new(),
    }
}

fn plan(folder: &Path, rounds: usize, engines: Vec<PlannedEngine>) -> Plan {
    Plan {
        model: "stub-model".to_string(),
        model_sha256: "00".to_string(),
        quantisation: "none".to_string(),
        threads: 1,
        context_tokens_per_request: 64,
        requests_served_at_once: 1,
        rounds,
        pause_seconds: 0,
        out: folder.join("out"),
        logs: folder.join("logs"),
        engines,
        workload: PlanWorkload::Chat,
    }
}

#[test]
fn the_order_rotates_by_one_engine_each_round() {
    assert_eq!(
        turn_order(3, 3),
        vec![
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 1),
            (1, 2),
            (1, 0),
            (2, 2),
            (2, 0),
            (2, 1)
        ]
    );
}

#[tokio::test]
async fn a_plan_with_a_twice_named_engine_or_a_remote_target_is_refused_before_anything_starts() {
    let folder = anet_test_support::private_temp_dir();
    let stub = start_stub_engine(true).await;
    let twice = plan(
        folder.path(),
        1,
        vec![
            planned("a", "exit 1".to_string(), &stub.target),
            planned("a", "exit 1".to_string(), &stub.target),
        ],
    );
    assert!(matches!(twice.check(), Err(CompareError::Plan(_))));

    let mut remote = planned("a", "exit 1".to_string(), &stub.target);
    remote.target = Some("tcp:192.0.2.1:80".to_string());
    let remote = plan(folder.path(), 1, vec![remote]);
    assert!(matches!(remote.check(), Err(CompareError::NotLoopback(_))));

    assert!(matches!(
        plan(folder.path(), 1, Vec::new()).check(),
        Err(CompareError::Plan(_))
    ));
}

/// Unix only: engines start through `sh -c`, which the tool builds for Unix
/// alone (`process.rs`).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn engines_are_started_and_stopped_in_turn_every_round_and_get_the_same_requests() {
    let folder = anet_test_support::private_temp_dir();
    let starts = folder.path().join("starts");
    let first = start_stub_engine(true).await;
    let second = start_stub_engine(true).await;
    let start_command = |name: &str| format!("echo {name} >> {}; exec sleep 60", starts.display());
    let two_rounds = plan(
        folder.path(),
        2,
        vec![
            planned("first", start_command("first"), &first.target),
            planned("second", start_command("second"), &second.target),
        ],
    );
    two_rounds.check().unwrap();

    let records = run_plan(&two_rounds).await.unwrap();

    let order = std::fs::read_to_string(&starts).unwrap();
    assert_eq!(
        order.lines().collect::<Vec<_>>(),
        ["first", "second", "second", "first"]
    );
    let first_texts = first.seen.user_texts.lock().unwrap().clone();
    let second_texts = second.seen.user_texts.lock().unwrap().clone();
    let one_at_a_time = |texts: &[String]| -> Vec<String> {
        texts
            .iter()
            .filter(|text| !text.starts_with("Task at_once") && !text.contains(END_OF_THE_REPORT))
            .cloned()
            .collect()
    };
    assert_eq!(one_at_a_time(&first_texts), one_at_a_time(&second_texts));
    assert_eq!(records.len(), 2);
    for record in &records {
        assert_eq!(record.recorded_passes, 2);
        for row in [
            "start.first_answer",
            "memory.peak",
            "short_prompt.output_rate",
            "at_once_4_deep_1000.seconds_for_all",
            "at_once_4_deep_2000.slowest_first_token",
        ] {
            assert!(
                matches!(record.cells[row], Cell::Measured { .. }),
                "{row}: {:?}",
                record.cells[row]
            );
        }
    }
}

/// specs/0149 RRK-12: a rerank run times both document counts on every
/// engine, notes whether the seal document came first, and records the
/// start and memory rows beside them.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_rerank_run_records_both_document_counts() {
    let folder = anet_test_support::private_temp_dir();
    let stub = start_stub_engine(true).await;
    let mut rerank = plan(
        folder.path(),
        2,
        vec![planned("stub", "exec sleep 60".to_string(), &stub.target)],
    );
    rerank.workload = PlanWorkload::Rerank;
    rerank.check().unwrap();

    let records = run_plan(&rerank).await.unwrap();

    assert!(
        stub.seen.user_texts.lock().unwrap().is_empty(),
        "no chat was sent"
    );
    let record = &records[0];
    for row in [
        "rerank_20.seconds",
        "rerank_200.seconds",
        "start.first_answer",
        "memory.peak",
    ] {
        assert!(
            matches!(record.cells[row], Cell::Measured { .. }),
            "{row}: {:?}",
            record.cells[row]
        );
    }
    assert!(!record.cells.contains_key("short_prompt.output_rate"));
    assert_eq!(
        record.notes["rerank_200.relevant_document_first"],
        "in 2 of 2 passes"
    );
    assert_eq!(record.notes["rerank_20.prompt_tokens"], "7");
}
