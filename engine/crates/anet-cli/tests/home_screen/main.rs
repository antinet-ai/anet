//! The screen of a bare `anet` on a real pseudo-terminal, against a
//! stand-in for the service that answers the routes the screen uses and
//! keeps what it was asked (specs/0199, TSC-1, TSC-2, TSC-4, TSC-5, TSC-9,
//! TSC-10, TSC-18, TSC-19). No model is loaded anywhere.

#![cfg(unix)]

mod live_pull;
mod load_command;
mod signed_in;
mod stand_in;
mod terminal;

use stand_in::{Behaviour, StandInService};
use std::path::Path;
use std::time::{Duration, Instant};
use terminal::{LONGEST_WAIT, OnATerminal, same_mode, set_size};

const ENTER_ALTERNATE_SCREEN: &str = "\x1b[?1049h";
const LEAVE_ALTERNATE_SCREEN: &str = "\x1b[?1049l";
const SHOW_CURSOR: &str = "\x1b[?25h";

fn against(service: &StandInService, columns: u16, rows: u16) -> OnATerminal {
    OnATerminal::start(&[], &[("ANET_SOCKET", &service.socket)], columns, rows)
}

/// TSC-1, TSC-4, TSC-18.
#[test]
fn a_bare_anet_opens_the_screen_shows_the_store_and_q_gives_the_terminal_back() {
    let service = StandInService::start(true);
    let mut anet = against(&service, 110, 30);
    let mode_before = anet.mode();
    anet.wait_for(ENTER_ALTERNATE_SCREEN);
    for shown in [
        "Models",
        "qwen3-4b",
        "reranker",
        "Loaded",
        "Activity",
        "3 of 24 GB",
        "idle 4 m",
    ] {
        anet.wait_for(shown);
    }
    assert!(
        !same_mode(&mode_before, &anet.mode()),
        "the keys come one at a time"
    );
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
    let text = anet.text();
    let left = text
        .rfind(LEAVE_ALTERNATE_SCREEN)
        .expect("the alternate screen is left");
    assert!(text[left..].contains(SHOW_CURSOR) || text[..left].rfind(SHOW_CURSOR).is_some());
    assert!(
        same_mode(&mode_before, &anet.mode()),
        "the terminal is in the mode it was found in"
    );
}

/// TSC-18: every way the screen ends gives the terminal back.
#[test]
fn a_signal_or_a_panic_gives_the_terminal_back_as_q_does() {
    let service = StandInService::start(true);
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        let mut anet = against(&service, 110, 30);
        let mode_before = anet.mode();
        anet.wait_for("qwen3-4b");
        anet.signal(signal);
        anet.ends();
        assert!(
            anet.text().contains(LEAVE_ALTERNATE_SCREEN),
            "signal {signal}"
        );
        assert!(same_mode(&mode_before, &anet.mode()), "signal {signal}");
    }
    let mut anet = OnATerminal::start(
        &[],
        &[
            ("ANET_SOCKET", &service.socket),
            ("ANET_SCREEN_PANICS_AFTER_ITS_FIRST_FRAME", Path::new("1")),
        ],
        110,
        30,
    );
    let mode_before = anet.mode();
    assert_ne!(anet.ends(), Some(0));
    let text = anet.text();
    let left = text
        .find(LEAVE_ALTERNATE_SCREEN)
        .expect("the alternate screen is left");
    let message = text
        .find("the screen was asked to panic")
        .expect("the panic's message");
    assert!(
        left < message,
        "the terminal is given back before the message is written"
    );
    assert!(same_mode(&mode_before, &anet.mode()));
}

/// TSC-2: the first frame comes from the CLI alone, and opening the screen
/// makes no site and writes no file.
#[test]
fn opening_the_screen_on_a_machine_without_a_site_creates_nothing() {
    let home = tempfile::tempdir().unwrap();
    let mut anet = OnATerminal::start(&[], &[("HOME", home.path())], 110, 30);
    anet.wait_for(ENTER_ALTERNATE_SCREEN);
    anet.wait_for("anet");
    anet.wait_for("no site on this machine yet");
    // Only the cells that differ from the first frame are written, so the
    // words that are new in the bottom line are looked for.
    anet.wait_for("a first model");
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
    let left_behind: Vec<_> = std::fs::read_dir(home.path()).unwrap().collect();
    assert!(left_behind.is_empty(), "{left_behind:?}");
}

/// TSC-5: one status request a second, and the store only when asked.
#[test]
fn an_idle_screen_asks_for_the_status_once_a_second_and_for_the_store_once() {
    let service = StandInService::start(true);
    let mut anet = against(&service, 110, 30);
    anet.wait_for("qwen3-4b");
    let asked_before = service.count("GET /v1/status");
    std::thread::sleep(Duration::from_secs(10));
    let asked_in_ten_seconds = service.count("GET /v1/status") - asked_before;
    assert!(
        (9..=11).contains(&asked_in_ten_seconds),
        "{asked_in_ten_seconds} status requests in 10 idle seconds"
    );
    assert_eq!(service.count("GET /v1/models"), 1);
    let written_idle = anet.text().len();
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(
        anet.text().len(),
        written_idle,
        "an unchanged screen writes nothing"
    );
    anet.press("r");
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(service.count("GET /v1/models"), 2);
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-9: where the service says a model does not fit, nothing is loaded.
#[test]
fn a_model_the_service_says_does_not_fit_is_not_loaded_from_its_card() {
    let service = StandInService::start(false);
    let mut anet = against(&service, 110, 30);
    anet.wait_for("reranker");
    anet.press("j\r");
    anet.wait_for("it needs more than is free");
    anet.press("l");
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(service.count("POST /v1/models/fit"), 1);
    assert_eq!(service.count("POST /v1/models/load"), 0);
    // Apart, so that the two are not read as one key with Alt held.
    anet.press("\x1b");
    std::thread::sleep(Duration::from_millis(300));
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-10: the conversation runs on the main screen, formatted, and `/bye`
/// comes back to the screen with the same row selected.
#[test]
fn chat_from_the_screen_leaves_it_for_the_conversation_and_bye_comes_back() {
    let service = StandInService::start(true);
    let mut anet = against(&service, 110, 40);
    anet.wait_for("qwen3-4b");
    anet.press("c");
    anet.wait_for("/raw");
    let text = anet.text();
    let left = text
        .find(LEAVE_ALTERNATE_SCREEN)
        .expect("the alternate screen is left");
    assert!(
        left < text.find("/raw").unwrap(),
        "left before the chat's header is written"
    );
    anet.press("what can you do\n");
    anet.wait_for("questions");
    anet.wait_for(": yes");
    let conversation = anet.words();
    assert!(
        conversation.contains("Answering questions"),
        "{conversation}"
    );
    assert!(!conversation[conversation.find("what can you do").unwrap()..].contains("**"));
    let entered_before = anet.text().matches(ENTER_ALTERNATE_SCREEN).count();
    anet.press("/bye\n");
    let until = Instant::now() + LONGEST_WAIT;
    while anet.text().matches(ENTER_ALTERNATE_SCREEN).count() == entered_before {
        assert!(Instant::now() < until, "the screen did not come back");
        std::thread::sleep(Duration::from_millis(50));
    }
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
    assert_eq!(service.count("POST /v1/chat/completions"), 1);
}

/// TSC-15: a service that refuses each action in turn. The reason is shown,
/// the store is read again, and the screen goes on.
#[test]
fn every_refused_action_shows_the_services_reason_and_changes_nothing_else() {
    let service = StandInService::start_with(Behaviour {
        load_is_refused_with: Some("the site keeps this model for others"),
        ..Behaviour::of_an_owner(true)
    });
    let mut anet = against(&service, 110, 30);
    let wait_until_listed = |times: usize| {
        let until = Instant::now() + LONGEST_WAIT;
        while service.count("GET /v1/models") < times {
            assert!(Instant::now() < until, "{:?}", service.requests());
            std::thread::sleep(Duration::from_millis(50));
        }
    };
    anet.wait_for("qwen3-4b");

    anet.press("j\r");
    anet.wait_for("l load");
    anet.press("l");
    anet.wait_for("the site keeps this model for others");
    wait_until_listed(2);

    // The stand-in has no route for these two and refuses them for it.
    anet.press("k\r");
    std::thread::sleep(Duration::from_millis(500));
    anet.press("u");
    anet.wait_for("the stand-in has no such route");
    wait_until_listed(3);

    anet.press("j\r");
    std::thread::sleep(Duration::from_millis(500));
    anet.press("d");
    anet.press("reranker\r");
    wait_until_listed(4);

    for refused in [
        "POST /v1/models/load",
        "POST /v1/models/unload",
        "DELETE /v1/models/reranker",
    ] {
        assert_eq!(service.count(refused), 1, "{refused}");
    }
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-19: a terminal that becomes too small says what it needs, and the
/// screen returns when the size does.
#[test]
fn a_resize_is_drawn_and_a_terminal_too_small_says_the_size_it_needs() {
    let service = StandInService::start(true);
    let mut anet = against(&service, 110, 30);
    anet.wait_for("qwen3-4b");
    set_size(&anet.terminal, 70, 30);
    anet.wait_for("anet needs 80 columns and 20 rows; this terminal has 70 and 30");
    let written_small = anet.text().len();
    set_size(&anet.terminal, 90, 24);
    let until = Instant::now() + LONGEST_WAIT;
    while !anet.text()[written_small..].contains("Models") {
        assert!(
            Instant::now() < until,
            "the screen did not return:\n{}",
            anet.words()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    anet.press("q");
    assert_eq!(anet.ends(), Some(0));
}

/// TSC-1: the prompt of specs/0153 stays reachable as `anet chat`.
#[test]
fn anet_chat_with_no_model_opens_the_prompt() {
    let service = StandInService::start(true);
    let mut anet = OnATerminal::start(&["chat"], &[("ANET_SOCKET", &service.socket)], 110, 30);
    anet.wait_for("Get started");
    anet.wait_for("/pull <model>");
    assert!(!anet.text().contains(ENTER_ALTERNATE_SCREEN));
    anet.press("/bye\n");
    assert_eq!(anet.ends(), Some(0));
}
