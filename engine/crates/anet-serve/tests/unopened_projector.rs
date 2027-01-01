//! specs/0203, PRJ-9, PRJ-10 and PRJ-17: a stored model whose projector ends
//! the runtime. Its load is refused, the service goes on, and another model
//! with a projector that opens is loaded. Such a model can be in the store
//! from a release before this one or in a signed bundle, so it is put there
//! past the import's own check. The measuring process is this program itself,
//! started again, so it has a `main` of its own. Needs `TEST_MODEL`.

mod common;

use anet_serve::MeasuringProgram;
use anet_serve::measuring::{
    MEASURE_COMMAND, PROJECTOR_COMMAND, run_measuring_process, run_projector_process,
};
use anet_test_support::projectors::SmallProjector;
use anet_test_support::{SIGNED_MODEL_NAME, SignedModelSite as Site};
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use common::{Connection, Running};
use serde_json::{Value, json};
use std::process::ExitCode;

const BUDGET: u64 = 16 << 30;
const ENDS_THE_RUNTIME: &str = "ends-the-runtime";
const SEES: &str = "sees";

fn main() -> ExitCode {
    if std::env::args().any(|argument| argument == PROJECTOR_COMMAND) {
        return run_projector_process();
    }
    if std::env::args().any(|argument| argument == MEASURE_COMMAND) {
        return run_measuring_process();
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(a_projector_that_ends_the_runtime_costs_one_load_and_no_service());
    println!("test result: ok. 1 passed");
    ExitCode::SUCCESS
}

fn store(site: &Site, name: &str, version: u64, projector: &SmallProjector) {
    let source = common::site_directory(site, name);
    let entry = format!("{name}.gguf");
    std::fs::hard_link(&site.model_path, source.join(&entry)).unwrap();
    std::fs::write(source.join("mmproj.gguf"), projector.whole_file()).unwrap();
    let spec = BundleSpec {
        role: ModelRole::explanation(),
        kind: BundleKind::Base,
        version,
        base_bundle: None,
        entry,
    };
    common::import_bundle(site, &source, &spec);
}

async fn load(person: &mut Connection, model: &str) -> (u16, Value) {
    person
        .request("POST", "/v1/models/load", Some(json!({ "model": model })))
        .await
}

async fn a_projector_that_ends_the_runtime_costs_one_load_and_no_service() {
    let site = Site::prepare(|_| {});
    let width = common::embedding_width(&site);
    let ends = common::small_projector(&site).with_shape("mm.0.weight", &[65, width]);
    store(&site, ENDS_THE_RUNTIME, 2, &ends);
    store(&site, SEES, 3, &common::small_projector(&site));
    let mut config = common::config(&site, BUDGET);
    config.measuring = Some(MeasuringProgram::this_one().unwrap());
    let running = Running::start(config).await;
    let mut person = running.connect().await;

    // It stays listed, so that it can be removed by its name.
    let listed = person.listed_with_figures(ENDS_THE_RUNTIME).await;
    assert_eq!(listed["media"], json!(["vision"]), "{listed}");

    for _ in 0..2 {
        let (status, refused) = load(&mut person, ENDS_THE_RUNTIME).await;
        assert_ne!(status, 200, "{refused}");
        let told = refused.to_string();
        for part in ["mlp", "the runtime stopped", "anet rm", "--no-projector"] {
            assert!(told.contains(part), "{part} in {told}");
        }
    }

    for (name, opens) in [(ENDS_THE_RUNTIME, json!(false)), (SEES, Value::Null)] {
        let answer = judged(&site, name).await;
        assert_eq!(answer["companion"]["opens"], opens, "{name}: {answer}");
    }

    for model in [SEES, SIGNED_MODEL_NAME] {
        let (status, answer) = load(&mut person, model).await;
        assert_eq!(status, 200, "{model}: {answer}");
    }
    running.stop().await;
}

/// What the service says of a stored model asked about by its name alone.
async fn judged(site: &Site, name: &str) -> Value {
    let options = antinet::ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..antinet::ConnectOptions::default()
    };
    let mut client = antinet::Client::connect(&options).await.unwrap();
    client
        .login("engineer", anet_test_support::PERSON_PASSWORD)
        .await
        .unwrap();
    client
        .judge_model(&antinet::ModelQuestion {
            name: name.to_string(),
            ..antinet::ModelQuestion::default()
        })
        .await
        .unwrap()
}
