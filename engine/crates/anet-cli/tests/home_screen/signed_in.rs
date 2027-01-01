//! The screen of a person signed in with `--as` (specs/0199, TSC-16,
//! TSC-40, TSC-41): one sign-in and one connection, a chat without a
//! second question, and a refusal that is final.

use crate::stand_in::{Behaviour, StandInService};
use crate::terminal::OnATerminal;
use std::time::Duration;

const PASSWORD: &str = "a passphrase of fifteen letters\n";

fn as_ada(service: &StandInService) -> OnATerminal {
    let anet = OnATerminal::start(
        &["--as", "ada"],
        &[("ANET_SOCKET", &service.socket)],
        110,
        30,
    );
    anet.wait_for("Password of ada");
    anet.press(PASSWORD);
    anet
}

fn sign_ins(service: &StandInService) -> usize {
    service.count("POST /v1/login")
}

#[test]
fn a_person_signs_in_once_keeps_one_connection_and_chats_without_a_second_question() {
    let service = StandInService::start(true);
    let mut anet = as_ada(&service);
    anet.wait_for("qwen3-4b");
    // The status is asked every second, a card asks the fit, and the
    // store is read again: all over the one connection.
    anet.press("j\r");
    anet.wait_for("reranker");
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
    anet.press("r");
    std::thread::sleep(Duration::from_secs(3));
    assert!(service.count("GET /v1/status") >= 3);
    assert!(service.count("POST /v1/models/fit") >= 1);
    assert_eq!(sign_ins(&service), 1, "{:?}", service.requests());
    assert_eq!(service.connections(), 1);

    // `?` names the command for a pull, and the catalog offers none.
    anet.press("?");
    anet.wait_for("anet pull --as ada");
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
    anet.press("p");
    anet.wait_for("back to models");
    anet.press("\r");
    std::thread::sleep(Duration::from_millis(500));
    assert!(!anet.words().replace(' ', "").contains("ypull"));
    anet.press("p");

    // The chat is the second session, signed in with the same password.
    anet.press("c");
    anet.wait_for("/raw");
    anet.press("what can you do\n");
    anet.wait_for(": yes");
    anet.press("/bye\n");
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(sign_ins(&service), 2);
    assert_eq!(anet.text().matches("Password of ada").count(), 1);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

#[test]
fn a_refused_sign_in_is_not_tried_again() {
    let service = StandInService::start_with(Behaviour {
        sign_in_is_refused: true,
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = as_ada(&service);
    std::thread::sleep(Duration::from_secs(5));
    assert_eq!(
        service.requests(),
        ["POST /v1/login"],
        "one sign-in and nothing after it"
    );
    anet.wait_for("the name or the password is wrong");
    anet.wait_for("open the screen again: anet --as ada");
    anet.press("r");
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(service.requests(), ["POST /v1/login"]);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

#[test]
fn after_the_session_has_ended_nothing_more_is_sent() {
    let service = StandInService::start_with(Behaviour {
        session_ends_after: Some(4),
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = as_ada(&service);
    // Only the cells that differ from the frame before are written, so
    // words are looked for that stood nowhere on that row.
    anet.wait_for("the session has ended");
    anet.wait_for("anet --as ada");
    let sent = service.requests().len();
    anet.press("r");
    std::thread::sleep(Duration::from_secs(4));
    assert_eq!(
        service.requests().len(),
        sent,
        "requests went on after the session had ended: {:?}",
        service.requests()
    );
    assert_eq!(sign_ins(&service), 1);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-38, TSC-39 on a real terminal: an operator's keys, and a service
/// of an older release.
#[test]
fn an_operator_sees_no_key_it_may_not_use_and_an_older_service_is_named() {
    let operator = StandInService::start_with(Behaviour {
        caller_may: Some(Vec::new()),
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = OnATerminal::start(&[], &[("ANET_SOCKET", &operator.socket)], 110, 30);
    anet.wait_for("qwen3-4b");
    anet.press("?");
    anet.wait_for("not offered to you here: load, unload, remove, pull, connections");
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
    anet.press("j\r");
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(
        operator.count("POST /v1/models/fit"),
        0,
        "the fit needs what an import needs"
    );
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));

    let older = StandInService::start_with(Behaviour {
        caller_may: None,
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = OnATerminal::start(&[], &[("ANET_SOCKET", &older.socket)], 110, 30);
    anet.wait_for("the service is of an older release: restart it");
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(
        older.count("GET /v1/models"),
        0,
        "nothing is offered or listed"
    );
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}
