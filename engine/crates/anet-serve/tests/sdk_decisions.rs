//! Every SDK's decision loop against the service on the sensor task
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
