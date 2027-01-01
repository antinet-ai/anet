//! What the screen offers its caller, and what it does once a person is
//! signed out (specs/0199, TSC-11, TSC-38 to TSC-41).

use super::tests::press;
use super::{
    Activity, Card, CatalogFit, Event, Fit, Focus, Key, Outcome, Request, Site, State, Verb, View,
    update,
};
use crate::home::view::keys::{keys_listed, keys_now, left_out_line};
use crate::home::view::tests::{EVERY_DECISION, ORANGE, frame, lines, pictured};

/// The pictured site for a caller who is allowed `decisions` and no other.
fn allowed(decisions: &[&str]) -> State {
    let mut state = pictured(110, 26);
    state.status.caller_may = decisions.iter().map(|action| action.to_string()).collect();
    state
}

fn offers(state: &State, key: &str) -> bool {
    keys_now(state).iter().any(|(offered, _)| *offered == key)
}

fn lists(state: &State, does: &str) -> bool {
    keys_listed(state).iter().any(|help| help.does == does)
}

/// The card of the row `down` rows below the first.
fn in_the_card_of(mut state: State, down: usize) -> (State, Vec<Request>) {
    let requests = press(&mut state, &format!("{}\n", "j".repeat(down)));
    (state, requests)
}

/// In the pictured store, by name: a loaded chat model and one that is not
/// loaded.
const LOADED_CHAT_MODEL: usize = 1;
const STORED_CHAT_MODEL: usize = 2;

#[test]
fn an_operator_chats_with_a_loaded_model_and_is_offered_nothing_else() {
    let operator = allowed(&[]);

    let mut on_a_loaded_model = operator.clone();
    assert_eq!(
        press(&mut on_a_loaded_model, "jc"),
        [Request::Chat("gpt-oss:20b".to_string())]
    );
    let mut on_a_stored_model = operator.clone();
    assert!(
        press(&mut on_a_stored_model, "jjc").is_empty(),
        "a chat with a model that is not loaded would load it"
    );

    let (card, requests) = in_the_card_of(operator.clone(), STORED_CHAT_MODEL);
    assert!(
        requests.is_empty(),
        "the fit is not asked without ImportBundle"
    );
    assert_eq!(
        card.card,
        Card::Model {
            name: "lfm2.5-8b-a1b".to_string(),
            fit: None
        }
    );
    for key in ["l", "u", "d", "c"] {
        assert!(!offers(&card, key), "{key} in {:?}", keys_now(&card));
        let mut pressed = card.clone();
        assert!(press(&mut pressed, key).is_empty(), "{key}");
        assert_eq!(pressed, card, "{key} does nothing");
    }

    let (card, _) = in_the_card_of(operator.clone(), LOADED_CHAT_MODEL);
    assert!(offers(&card, "c"));
    assert!(!offers(&card, "u") && !offers(&card, "d"));
    let mut pressed = card.clone();
    assert!(press(&mut pressed, "u").is_empty() && press(&mut pressed, "d").is_empty());
    assert_eq!(pressed, card);

    let mut on_loaded = operator.clone();
    press(&mut on_loaded, "\t");
    assert_eq!(on_loaded.focus, Focus::Loaded);
    assert!(!offers(&on_loaded, "u"));
    assert!(press(&mut on_loaded, "u").is_empty());

    let mut wanting_connections = operator.clone();
    assert!(!offers(&wanting_connections, "n"));
    assert!(press(&mut wanting_connections, "n").is_empty());
    assert_eq!(wanting_connections.view, View::Models);

    let mut in_the_catalog = operator.clone();
    assert!(press(&mut in_the_catalog, "p").is_empty());
    assert_eq!(in_the_catalog.view, View::Catalog, "the catalog stays open");
    assert!(!offers(&in_the_catalog, "Enter"));
    assert!(press(&mut in_the_catalog, "\n").is_empty());
    assert_eq!(in_the_catalog.card, Card::Resting);

    assert!(lists(&operator, "chat"));
    for left_out in ["load", "unload", "remove", "connections"] {
        assert!(!lists(&operator, left_out), "{left_out}");
    }
    assert_eq!(
        left_out_line(&operator).as_deref(),
        Some("not offered to you here: load, unload, remove, pull, connections")
    );
    let mut asking_for_the_keys = operator;
    press(&mut asking_for_the_keys, "?");
    let drawn = lines(&frame(&asking_for_the_keys, ORANGE)).join("\n");
    assert!(drawn.contains("not offered to you here: load, unload, remove, pull"));
    assert!(!drawn.contains("anet rm"), "{drawn}");
}

#[test]
fn each_decision_brings_its_keys() {
    let everyone = allowed(&EVERY_DECISION);
    assert_eq!(left_out_line(&everyone), None);
    assert_eq!(keys_listed(&everyone).len(), 18);

    let engineer = allowed(&["LoadModel", "UnloadModel", "ImportBundle"]);
    assert_eq!(
        left_out_line(&engineer).as_deref(),
        Some("not offered to you here: connections")
    );
    let (mut card, requests) = in_the_card_of(engineer.clone(), STORED_CHAT_MODEL);
    assert_eq!(requests, [Request::Fit("lfm2.5-8b-a1b".to_string())]);
    update(
        &mut card,
        Event::Fit {
            model: "lfm2.5-8b-a1b".to_string(),
            fit: Fit::Fits,
        },
    );
    for key in ["l", "c", "d"] {
        assert!(offers(&card, key), "{key}");
    }
    assert_eq!(
        press(&mut card.clone(), "l"),
        [Request::Load("lfm2.5-8b-a1b".to_string())]
    );
    assert_eq!(
        press(&mut card.clone(), "c"),
        [Request::Chat("lfm2.5-8b-a1b".to_string())]
    );

    // Loading alone does not unload, and removing a loaded model unloads it.
    let loads_only = allowed(&["LoadModel", "ImportBundle"]);
    let (card, _) = in_the_card_of(loads_only.clone(), LOADED_CHAT_MODEL);
    assert!(!offers(&card, "u") && !offers(&card, "d"));
    let (card, _) = in_the_card_of(loads_only, STORED_CHAT_MODEL);
    assert!(
        offers(&card, "d"),
        "a model that is not loaded needs no unload"
    );

    let mut without_chat = allowed(&EVERY_DECISION);
    for model in &mut without_chat.models {
        model.may_chat = false;
    }
    assert!(press(&mut without_chat.clone(), "jc").is_empty());
    assert!(!lists(&without_chat, "chat"));
    assert_eq!(
        left_out_line(&without_chat).as_deref(),
        Some("not offered to you here: chat")
    );

    let mut manages_connections = allowed(&["ManageConnections"]);
    assert!(offers(&manages_connections, "n"));
    assert_eq!(
        press(&mut manages_connections, "n"),
        [Request::ListConnections]
    );
    // The decision is taken away while the view is open: the view is
    // still left by its key, and reading again asks for no connections.
    manages_connections.status.caller_may.clear();
    assert_eq!(
        press(&mut manages_connections.clone(), "r"),
        [Request::ListModels]
    );
    assert!(press(&mut manages_connections, "n").is_empty());
    assert_eq!(manages_connections.view, View::Models);

    // Before the service has answered, nothing is known, and nothing that
    // needs a decision is asked.
    let mut not_asked_yet = allowed(&EVERY_DECISION);
    not_asked_yet.site = Site::NotAskedYet;
    assert!(press(&mut not_asked_yet, "n").is_empty());
    assert_eq!(not_asked_yet.view, View::Models);
}

#[test]
fn a_refused_action_and_r_read_the_listing_again() {
    let mut state = allowed(&[]);
    let refused = Activity {
        verb: Verb::Unload,
        model: "qwen3:4b".to_string(),
        outcome: Outcome::Failed,
        detail: "403 refused: an operator may not unload".to_string(),
    };
    assert_eq!(
        update(&mut state, Event::Ended(refused)),
        [Request::ListModels]
    );
    assert_eq!(press(&mut state, "r"), [Request::ListModels]);
}

#[test]
fn without_a_site_the_first_pull_is_offered_whoever_asks() {
    let mut state = allowed(&[]);
    state.site = Site::None;
    state.models.clear();
    assert!(offers(&state, "p"));
    assert_eq!(left_out_line(&state), None, "no site has decided anything");
    press(&mut state, "p");
    assert!(offers(&state, "Enter"));
    press(&mut state, "\n");
    assert!(matches!(state.card, Card::Pull { .. }));
    assert_eq!(
        press(&mut state, "y"),
        [Request::Pull("gemma4:e4b".to_string())]
    );
}

/// TSC-40.
#[test]
fn a_person_signed_in_is_sent_to_the_command_for_a_pull() {
    let mut state = allowed(&EVERY_DECISION);
    state.signed_in_as = Some("ada".to_string());
    assert_eq!(
        left_out_line(&state).as_deref(),
        Some("not offered to you here: pull (anet pull --as ada)")
    );
    assert_eq!(keys_listed(&state).len(), 18, "every other key stays");
    press(&mut state, "p");
    assert_eq!(state.view, View::Catalog);
    assert!(!offers(&state, "Enter"));
    assert!(press(&mut state, "\n").is_empty());
    assert_eq!(state.card, Card::Resting);
}

/// TSC-41.
#[test]
fn once_signed_out_nothing_more_is_sent() {
    let mut state = allowed(&EVERY_DECISION);
    state.signed_in_as = Some("ada".to_string());
    let ended = Site::SignedOut("the session has ended".to_string());
    assert!(update(&mut state, Event::Status(Err(ended.clone()))).is_empty());
    assert_eq!(state.site, ended);
    assert_eq!(keys_now(&state), [("q", "quit".to_string())]);
    assert!(!lists(&state, "read the store again") && !lists(&state, "connections"));
    for keys in ["r", "\n", "jc", "n", "\tu", "p\ny"] {
        let mut pressed = state.clone();
        assert!(
            press(&mut pressed, keys).is_empty(),
            "{keys:?} sent a request"
        );
    }
    let later = pictured(110, 26).status;
    assert!(update(&mut state, Event::Status(Ok(later))).is_empty());
    assert!(update(&mut state, Event::Status(Err(Site::ServiceStopped))).is_empty());
    assert_eq!(
        state.site, ended,
        "no later answer signs the person in again"
    );
    let strip = lines(&frame(&state, ORANGE)).join("\n");
    assert!(strip.contains("● the session has ended"), "{strip}");
    assert!(
        strip.contains("open the screen again: anet --as ada"),
        "{strip}"
    );
    // A download still runs in the pictured state, so leaving asks first;
    // stopping it and leaving need no service.
    assert_eq!(
        press(&mut state, "qy"),
        [
            Request::StopPull("gemma4:26b-a4b".to_string()),
            Request::Leave
        ]
    );
}

/// TSC-39: a service that does not say what the caller may do is shown as
/// one of an older release, and none of the actions is offered.
#[test]
fn a_service_of_an_older_release_is_named_and_offers_nothing() {
    let mut state = allowed(&EVERY_DECISION);
    let older = Site::Failing(super::OLDER_SERVICE.to_string());
    update(&mut state, Event::Status(Err(older)));
    assert_eq!(keys_now(&state), [("q", "quit".to_string())]);
    let strip = lines(&frame(&state, ORANGE)).join("\n");
    assert!(
        strip.contains("the service is of an older release: restart it"),
        "{strip}"
    );
    assert!(!lists(&state, "read the store again"));
    for keys in ["jc", "j\nl", "j\nu", "j\nd", "p\ny", "n", "r"] {
        let mut pressed = state.clone();
        assert!(
            press(&mut pressed, keys).is_empty(),
            "{keys:?} sent a request"
        );
    }
    assert!(!offers(&state, "n"));
    for left_out in ["chat", "load", "unload", "remove", "connections"] {
        assert!(!lists(&state, left_out), "{left_out}");
    }

    // A listing that does not say it either shows no model to act on.
    let mut listed = allowed(&EVERY_DECISION);
    update(
        &mut listed,
        Event::Models(Err(super::OLDER_SERVICE.to_string())),
    );
    assert!(listed.models.is_empty());
    assert_eq!(listed.activities[0].detail, super::OLDER_SERVICE);
}

/// TSC-38: a load follows a fit that says yes, and the fit needs what an
/// import needs, so a caller who may load and may not import is told that
/// load is left out.
#[test]
fn a_caller_who_may_load_and_not_import_is_told_that_load_is_left_out() {
    let state = allowed(&["LoadModel", "UnloadModel"]);
    assert_eq!(
        left_out_line(&state).as_deref(),
        Some("not offered to you here: load, remove, pull, connections")
    );
    let (card, requests) = in_the_card_of(state, STORED_CHAT_MODEL);
    assert!(requests.is_empty());
    assert!(!offers(&card, "l"));
    assert!(offers(&card, "c"), "a chat loads the model without a fit");
}

/// TSC-7 with TSC-38: whatever the caller may do, no key acts that `?`
/// does not list for that caller.
#[test]
fn no_key_acts_for_a_caller_that_the_list_of_keys_leaves_out() {
    let mut signed_out = allowed(&EVERY_DECISION);
    signed_out.signed_in_as = Some("ada".to_string());
    update(
        &mut signed_out,
        Event::Status(Err(Site::SignedOut("the session has ended".to_string()))),
    );
    let mut older = allowed(&EVERY_DECISION);
    update(
        &mut older,
        Event::Status(Err(Site::Failing(super::OLDER_SERVICE.to_string()))),
    );
    let mut signed_in = allowed(&EVERY_DECISION);
    signed_in.signed_in_as = Some("ada".to_string());
    let callers = [
        allowed(&[]),
        allowed(&["LoadModel"]),
        allowed(&["LoadModel", "UnloadModel", "ImportBundle"]),
        signed_in,
        signed_out,
        older,
    ];
    for caller in callers {
        let mut in_a_card = caller.clone();
        press(&mut in_a_card, "j\n");
        let mut in_the_catalog = caller.clone();
        press(&mut in_the_catalog, "p");
        let mut on_loaded = caller.clone();
        press(&mut on_loaded, "\t");
        for state in [caller.clone(), in_a_card, in_the_catalog, on_loaded] {
            let named: Vec<&str> = keys_listed(&state)
                .iter()
                .flat_map(|help| help.key.split(' '))
                .collect();
            for character in ' '..='~' {
                let mut after = state.clone();
                let requests = update(&mut after, Event::Key(Key::Character(character)));
                let acted = !requests.is_empty() || after != state;
                let closes_a_card = state.card != Card::Resting && after.card == Card::Resting;
                if acted && !closes_a_card {
                    assert!(
                        named.contains(&character.to_string().as_str()),
                        "{character:?} acts for a caller with {:?} on {:?} in {:?} and is not listed",
                        state.status.caller_may,
                        state.site,
                        state.card
                    );
                }
            }
        }
    }
}

/// TSC-45: the screen asks every second, so it ends the session itself
/// when the person has pressed no key for the site's idle limit.
#[test]
fn a_person_who_presses_no_key_for_the_idle_limit_is_signed_out() {
    let mut state = allowed(&EVERY_DECISION);
    state.signed_in_as = Some("ada".to_string());
    state.status.session_idle_seconds = 120;
    for _ in 0..119 {
        assert!(update(&mut state, Event::Tick).is_empty());
    }
    assert!(
        press(&mut state, "j").is_empty(),
        "a key starts the count again"
    );
    for _ in 0..119 {
        assert!(update(&mut state, Event::Tick).is_empty());
    }
    assert_eq!(update(&mut state, Event::Tick), [Request::SignOut]);
    assert_eq!(
        state.site,
        Site::SignedOut("signed out after 2 minutes without a key".to_string())
    );
    let mut a_minute = allowed(&EVERY_DECISION);
    a_minute.signed_in_as = Some("ada".to_string());
    a_minute.status.session_idle_seconds = 60;
    a_minute.seconds_without_a_key = 59;
    update(&mut a_minute, Event::Tick);
    assert_eq!(
        a_minute.site,
        Site::SignedOut("signed out after 1 minute without a key".to_string())
    );
    assert!(update(&mut state, Event::Tick).is_empty(), "once only");
    assert!(press(&mut state, "r").is_empty());

    // The account's own session, with no person signed in, stays.
    let mut owner = allowed(&EVERY_DECISION);
    owner.status.session_idle_seconds = 2;
    for _ in 0..10 {
        assert!(update(&mut owner, Event::Tick).is_empty());
    }
    assert_eq!(owner.site, Site::Answering);
}

/// TSC-11: where no site exists the catalog is judged against the memory a
/// first site would be given, and where a site's service does not answer
/// it is not judged.
#[test]
fn without_a_site_the_catalog_is_judged_against_a_first_sites_memory() {
    let mut state = pictured(110, 26);
    state.site = Site::None;
    state.status = Default::default();
    state.models.clear();
    let needs: Vec<u64> = state
        .catalog_rows()
        .iter()
        .map(|row| row.needs_bytes)
        .collect();
    let (smallest, largest) = (*needs.iter().min().unwrap(), *needs.iter().max().unwrap());
    assert!(smallest < largest);

    state.first_site_budget_bytes = Some(largest - 1);
    for row in state.catalog_rows() {
        let expected = if row.needs_bytes < largest {
            CatalogFit::Now
        } else {
            CatalogFit::No
        };
        assert_eq!(row.fit, expected, "{}", row.name);
    }
    assert_eq!(state.memory_for_loads(), Some((largest - 1, largest - 1)));

    state.first_site_budget_bytes = None;
    state.site = Site::ServiceStopped;
    for row in state.catalog_rows() {
        assert_eq!(row.fit, CatalogFit::NotJudged, "{}", row.name);
    }
    assert_eq!(state.memory_for_loads(), None);
}
