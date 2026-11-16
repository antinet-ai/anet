//! Every SDK's decision loop against the service on the sensor task, the
//! Rust SDK's in this process (specs/0059 RS-6) and the others as programs
//! (specs/0055 PY-2, PY-4, PY-6, PY-8, PY-12; specs/0056 NODE-2, NODE-4,
//! NODE-6, NODE-8, NODE-12; specs/0057 CS-2, CS-5, CS-7, CS-9, CS-13), in a
//! process of its own, since the decision runtime loads once per process.
//! Needs what `decisions.rs` needs, and `uv`, `npm` and `dotnet`.

mod common;
mod decision_site;

use anet_sensors::TASK_NAME;
use anet_test_support::PERSON_PASSWORD;
use common::Running;
use common::sdk::{Sdk, run_sdk};
use decision_site::{
    DecisionSite, EXPLANATION_MODEL, THRESHOLD, case, put_settings, signals, task_settings,
};

/// One service, and the SDKs one after another on it, each with a case of
/// its own. Ignored because each SDK's tool fetches the locked packages on
/// its first run; run it with `--ignored`.
#[tokio::test]
#[ignore]
async fn the_sdks_run_the_decision_loop() {
    let signals = signals();
    let site = DecisionSite::prepare(|settings| {
        settings.serve.keep_alive_seconds = 0;
    });
    let running = Running::start(site.config()).await;
    put_settings(&running, |settings| {
        settings["serve"]["explanation_model"] = serde_json::json!(EXPLANATION_MODEL);
        settings["tasks"][TASK_NAME] = task_settings(&signals.reference, THRESHOLD);
    })
    .await;
    rust_client_runs_the_decision_loop(
        &running,
        &case("rust-sdk-sensor", 1, &signals.normal)["case"],
    )
    .await;
    for sdk in Sdk::ALL {
        let source = format!("{}-sdk-sensor", sdk.name());
        let calm_case = case(&source, 1, &signals.normal)["case"].to_string();
        run_sdk(
            sdk,
            &running.socket_path,
            "decisions",
            &[
                ("ANET_TEST_TASK", TASK_NAME.to_string()),
                ("ANET_TEST_CALM_CASE", calm_case),
                ("ANET_TEST_OPERATOR", "operator".to_string()),
                ("ANET_TEST_OBSERVER", "observer".to_string()),
                ("ANET_TEST_PASSWORD", PERSON_PASSWORD.to_string()),
            ],
        )
        .await;
    }
    running.stop().await;
}

/// specs/0059 RS-2, RS-6, RS-8: the Rust SDK's decision loop on the same
/// service: the program decides, a person acts, an observer reads it.
async fn rust_client_runs_the_decision_loop(running: &Running, calm_case: &serde_json::Value) {
    use anet_client::{Action, Client, ConnectOptions, Explanation};
    let options = ConnectOptions {
        socket: Some(running.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut program = Client::connect(&options).await.unwrap();
    assert!(
        program
            .tasks()
            .await
            .unwrap()
            .iter()
            .any(|listed| listed["name"] == TASK_NAME)
    );
    assert_eq!(program.load_task(TASK_NAME).await.unwrap()["loaded"], true);
    let decision = program.decide(TASK_NAME, calm_case).await.unwrap();
    assert!(decision.to_person && decision.confidence < decision.threshold);
    assert_eq!(
        (decision.task.as_str(), decision.label.as_str()),
        (TASK_NAME, "not-real")
    );
    assert_eq!(
        (
            decision.id.len(),
            decision.model_digest.len(),
            decision.model_version
        ),
        (64, 64, 1)
    );
    match program.explanation(TASK_NAME, &decision.id).await.unwrap() {
        Explanation::Written { id, text } => assert!(id == decision.id && !text.trim().is_empty()),
        Explanation::Failed { error, .. } => panic!("the explanation failed: {error}"),
    }
    let refused = program
        .act(TASK_NAME, &decision.id, &Action::Confirm, None)
        .await
        .unwrap_err();
    assert_eq!(refused.status(), Some(403), "{refused}");
    let mut operator = Client::connect(&options).await.unwrap();
    operator.login("operator", PERSON_PASSWORD).await.unwrap();
    let reassign = Action::Reassign {
        assignee: "night shift".into(),
    };
    operator
        .act(TASK_NAME, &decision.id, &reassign, Some("check the seal"))
        .await
        .unwrap();
    let mut observer = Client::connect(&options).await.unwrap();
    observer.login("observer", PERSON_PASSWORD).await.unwrap();
    let records = observer.records(None, None).await.unwrap();
    let records = records["records"].as_array().unwrap();
    assert!(
        records
            .iter()
            .any(|record| record["id"] == decision.id.as_str() && record["sent_to_person"] == true)
    );
    assert!(
        records
            .iter()
            .any(|record| record["decision"] == decision.id.as_str()
                && record["action"] == "reassign"
                && record["assignee"] == "night shift")
    );
}
