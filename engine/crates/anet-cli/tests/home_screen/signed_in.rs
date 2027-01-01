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
    // While the conversation has the terminal the screen asks nothing.
    let asked = service.count("GET /v1/status");
    std::thread::sleep(Duration::from_secs(3));
    assert_eq!(service.count("GET /v1/status"), asked);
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

/// TSC-41: a refusal is final even where the two halves of the screen
/// reach for the connection at the same moment.
#[test]
fn a_slow_refused_sign_in_is_sent_once_whatever_is_pressed_meanwhile() {
    let service = StandInService::start_with(Behaviour {
        sign_in_is_refused: true,
        sign_in_takes: Duration::from_secs(2),
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = as_ada(&service);
    std::thread::sleep(Duration::from_millis(600));
    anet.press("r");
    anet.press("n");
    anet.wait_for("the name or the password is wrong");
    std::thread::sleep(Duration::from_secs(4));
    assert_eq!(service.requests(), ["POST /v1/login"]);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-41: a session that ends while a load runs. The status waits for the
/// same connection meanwhile, and must not sign in when it gets its turn.
#[test]
fn a_session_that_ends_during_a_load_is_not_opened_again() {
    let service = StandInService::start_with(Behaviour {
        load_outlives_the_session_by: Some(Duration::from_secs(3)),
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = as_ada(&service);
    anet.wait_for("qwen3-4b");
    anet.press("j\r");
    anet.wait_for("l load");
    anet.press("l");
    anet.wait_for("the session has ended");
    let sent = service.requests().len();
    std::thread::sleep(Duration::from_secs(4));
    assert_eq!(sign_ins(&service), 1, "{:?}", service.requests());
    assert_eq!(service.requests().len(), sent, "{:?}", service.requests());
    assert_eq!(service.connections(), 1);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-45: the screen's own questions keep a session in use, so it ends
/// the session itself when no key was pressed for the site's idle limit.
#[test]
fn a_screen_left_alone_signs_the_person_out_after_the_idle_limit() {
    let service = StandInService::start_with(Behaviour {
        session_idle_seconds: 4,
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = as_ada(&service);
    anet.wait_for("qwen3-4b");
    anet.wait_for("signed out after 4 seconds without a key");
    let until = std::time::Instant::now() + crate::terminal::LONGEST_WAIT;
    while service.count("POST /v1/logout") == 0 {
        assert!(std::time::Instant::now() < until, "no logout was sent");
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(service.count("POST /v1/logout"), 1);
    let sent = service.requests().len();
    std::thread::sleep(Duration::from_secs(3));
    assert_eq!(service.requests().len(), sent, "{:?}", service.requests());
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
    anet.press("r");
    anet.press("n");
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(
        older.count("GET /v1/models") + older.count("GET /v1/connections"),
        0,
        "nothing is offered, listed or read again"
    );
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));

    // A person is signed out of such a service, so that asking it every
    // second does not keep the session in use.
    let mut anet = as_ada(&older);
    anet.wait_for("the service is of an older release: restart it");
    anet.wait_for("anet --as ada");
    let sent = older.requests().len();
    std::thread::sleep(Duration::from_secs(3));
    assert_eq!(older.requests().len(), sent, "{:?}", older.requests());
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}
