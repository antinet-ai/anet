//! `anet load <model>` against the stand-in service (specs/0199, TSC-43).

use crate::stand_in::{Behaviour, StandInService};
use std::process::{Command, Output};

fn anet_load(service: &StandInService, model: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(["load", model])
        .env("ANET_SOCKET", &service.socket)
        .env_remove("ANET_HOME")
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn a_model_is_loaded_without_a_message_and_a_loaded_one_is_left_alone() {
    let service = StandInService::start(true);
    let loaded = anet_load(&service, "reranker");
    assert!(loaded.status.success(), "{}", text(&loaded.stderr));
    assert_eq!(text(&loaded.stdout), "loaded reranker\n");
    assert_eq!(service.count("POST /v1/models/load"), 1);

    let already = anet_load(&service, "qwen3:4b");
    assert!(already.status.success(), "{}", text(&already.stderr));
    assert_eq!(text(&already.stdout), "qwen3-4b is loaded already\n");
    assert_eq!(service.count("POST /v1/models/load"), 1, "no second load");
}

#[test]
fn a_model_that_is_not_here_fails_and_nothing_but_the_listing_is_asked() {
    let service = StandInService::start(true);
    let missing = anet_load(&service, "gemma4:e4b");
    assert!(!missing.status.success());
    assert!(
        text(&missing.stderr).contains("gemma4-e4b is not on this machine"),
        "{}",
        text(&missing.stderr)
    );
    assert_eq!(service.requests(), ["GET /v1/models"]);
}

#[test]
fn a_refused_load_fails_with_the_services_reason() {
    let service = StandInService::start_with(Behaviour {
        load_is_refused_with: Some("an operator may not load a model"),
        ..Behaviour::of_an_owner(true)
    });
    let refused = anet_load(&service, "reranker");
    assert!(!refused.status.success());
    assert!(
        text(&refused.stderr).contains("an operator may not load a model"),
        "{}",
        text(&refused.stderr)
    );
    assert!(text(&refused.stdout).is_empty());
}

#[test]
fn the_help_lists_the_command() {
    let help = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(["help", "--all"])
        .output()
        .unwrap();
    assert!(
        text(&help.stdout).contains("load <model>"),
        "{}",
        text(&help.stdout)
    );
}
