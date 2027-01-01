//! The state after keys and answers (specs/0199, TSC-5, TSC-7, TSC-8,
//! TSC-9, TSC-12, TSC-13, TSC-35).

use super::{
    Activity, Card, CatalogFit, Event, Fit, Focus, Key, Outcome, Request, Site, Sort, State, Verb,
    View, update,
};
use crate::home::view::keys::EVERY_KEY;
use crate::home::view::tests::{GIB, pictured};

fn press(state: &mut State, keys: &str) -> Vec<Request> {
    let mut requests = Vec::new();
    for character in keys.chars() {
        let key = match character {
            '\n' => Key::Enter,
            '\u{1b}' => Key::Escape,
            '\t' => Key::Tab,
            '\u{8}' => Key::Backspace,
            other => Key::Character(other),
        };
        requests.extend(update(state, Event::Key(key)));
    }
    requests
}

fn selected_name(state: &State) -> String {
    state
        .selected_model()
        .map(|row| row.name)
        .unwrap_or_default()
}

#[test]
fn arrows_and_letters_move_the_one_selected_row() {
    let mut state = pictured(110, 26);
    assert_eq!(selected_name(&state), "embedder");
    press(&mut state, "jj");
    assert_eq!(selected_name(&state), "lfm2.5-8b-a1b");
    update(&mut state, Event::Key(Key::Up));
    assert_eq!(selected_name(&state), "gpt-oss:20b");
    press(&mut state, "G");
    assert_eq!(selected_name(&state), "reranker");
    update(&mut state, Event::Key(Key::Down));
    assert_eq!(
        selected_name(&state),
        "reranker",
        "the last row stays selected"
    );
    press(&mut state, "g");
    assert_eq!(state.selected, 0);
    update(&mut state, Event::Key(Key::PageDown));
    assert_eq!(selected_name(&state), "reranker");
    update(&mut state, Event::Key(Key::PageUp));
    assert_eq!(state.selected, 0);
}

#[test]
fn tab_moves_the_focus_and_sort_and_kind_change_the_rows() {
    let mut state = pictured(110, 26);
    press(&mut state, "\t");
    assert_eq!(state.focus, Focus::Loaded);
    press(&mut state, "\t");
    assert_eq!(state.focus, Focus::Activity);
    press(&mut state, "\t");
    assert_eq!(state.focus, Focus::Table);

    press(&mut state, "s");
    assert_eq!(state.sort, Sort::Size);
    assert_eq!(state.model_rows()[0].name, "gpt-oss:20b");
    press(&mut state, "s");
    assert_eq!(state.sort, Sort::LastUsed);
    let order: Vec<String> = state.model_rows().into_iter().map(|row| row.name).collect();
    assert_eq!(
        order[..4],
        ["gpt-oss:20b", "qwen2.5-coder:1.5b", "qwen3:4b", "reranker"],
        "in use, then the one used last"
    );
    press(&mut state, "s");
    assert_eq!(state.sort, Sort::Name);

    press(&mut state, "f");
    assert_eq!(state.kind_shown.as_deref(), Some("chat"));
    assert!(state.model_rows().iter().all(|row| row.kind == "chat"));
    press(&mut state, "fff");
    assert_eq!(state.kind_shown.as_deref(), Some("reranker"));
    press(&mut state, "f");
    assert_eq!(
        state.kind_shown, None,
        "after the last kind every kind shows again"
    );
}

#[test]
fn a_search_narrows_a_table_of_200_rows_by_name_or_kind_and_escape_changes_nothing() {
    let mut state = pictured(110, 26);
    let one = state.models[0].clone();
    state.models = (0..200)
        .map(|number| {
            let mut model = one.clone();
            model.name = format!("model-{number:03}");
            model.kind = if number % 50 == 7 { "reranker" } else { "chat" }.to_string();
            model
        })
        .collect();
    press(&mut state, "G");
    assert_eq!(state.selected, 199);
    let requests = press(&mut state, "/15");
    assert!(requests.is_empty());
    assert!(state.searching);
    let names: Vec<String> = state.model_rows().into_iter().map(|row| row.name).collect();
    assert_eq!(names.len(), 12, "{names:?}");
    assert!(names.contains(&"model-015".to_string()) && names.contains(&"model-150".to_string()));
    assert_eq!(
        state.selected, 11,
        "the selection stays inside the rows that are left"
    );
    press(&mut state, "\u{8}\u{8}rerank\n");
    assert!(!state.searching);
    assert_eq!(
        state.model_rows().len(),
        4,
        "the kind is searched as the name is"
    );
    // Letters typed into a search are text, never keys.
    press(&mut state, "/q");
    assert_eq!(state.search, "rerankq");
    press(&mut state, "\u{1b}");
    assert_eq!((state.search.as_str(), state.model_rows().len()), ("", 200));
}

#[test]
fn enter_opens_the_card_of_the_model_and_asks_the_service_before_a_load() {
    let mut state = pictured(110, 26);
    press(&mut state, "jj");
    let requests = press(&mut state, "\n");
    assert_eq!(requests, [Request::Fit("lfm2.5-8b-a1b".to_string())]);
    assert_eq!(
        state.card,
        Card::Model {
            name: "lfm2.5-8b-a1b".to_string(),
            fit: Some(Fit::Asked)
        }
    );
    assert!(
        press(&mut state, "l").is_empty(),
        "nothing is loaded before the answer"
    );
    update(
        &mut state,
        Event::Fit {
            model: "lfm2.5-8b-a1b".to_string(),
            fit: Fit::Fits,
        },
    );
    assert_eq!(
        press(&mut state, "l"),
        [Request::Load("lfm2.5-8b-a1b".to_string())]
    );
    assert_eq!(state.card, Card::Resting);
}

/// TSC-9: a model that does not fit names the loaded model that would have
/// to go, and nothing is loaded unless the person asks for exactly that.
#[test]
fn a_model_that_does_not_fit_is_loaded_only_by_the_key_that_names_what_goes() {
    let mut state = pictured(110, 26);
    state.status.reserved_bytes = 24 * GIB - 36 * GIB / 10;
    press(&mut state, "jj\n");
    update(
        &mut state,
        Event::Fit {
            model: "lfm2.5-8b-a1b".to_string(),
            fit: Fit::Refused("it needs 6.2 GB".to_string()),
        },
    );
    assert!(
        press(&mut state, "l").is_empty(),
        "no load of a model that does not fit"
    );
    let room_from = state.unload_that_makes_room(62 * GIB / 10, "lfm2.5-8b-a1b");
    assert_eq!(room_from.map(|model| model.name.as_str()), Some("qwen3:4b"));
    assert_eq!(
        press(&mut state, "u"),
        [Request::UnloadThenLoad {
            unload: "qwen3:4b".to_string(),
            load: "lfm2.5-8b-a1b".to_string()
        }]
    );
}

#[test]
fn chat_and_unload_are_offered_for_what_the_model_is() {
    let mut state = pictured(110, 26);
    assert!(
        press(&mut state, "c").is_empty(),
        "an embedding model does not chat"
    );
    press(&mut state, "j");
    assert_eq!(
        press(&mut state, "c"),
        [Request::Chat("gpt-oss:20b".to_string())]
    );
    assert!(
        press(&mut state, "\n").is_empty(),
        "a loaded model is not asked about again"
    );
    assert_eq!(
        press(&mut state, "u"),
        [Request::Unload("gpt-oss:20b".to_string())]
    );
    press(&mut state, "\t");
    assert_eq!(
        press(&mut state, "ju"),
        [Request::Unload("qwen3:4b".to_string())]
    );
}

/// TSC-13.
#[test]
fn a_model_is_removed_only_by_its_typed_name_and_never_while_it_answers() {
    let mut state = pictured(110, 26);
    press(&mut state, "\nd");
    assert!(matches!(state.card, Card::Remove { .. }));
    assert!(
        press(&mut state, "embedde\n").is_empty(),
        "a wrong name removes nothing"
    );
    assert!(matches!(state.card, Card::Remove { .. }));
    assert_eq!(
        press(&mut state, "r\n"),
        [Request::Remove("embedder".to_string())]
    );

    press(&mut state, "j\nd");
    assert!(press(&mut state, "gpt-oss:20b\n").is_empty());
    let refused = &state.activities[0];
    assert_eq!(
        (refused.verb, refused.outcome),
        (Verb::Remove, Outcome::Failed)
    );
    assert!(refused.detail.contains("it is answering"), "{refused:?}");
}

/// TSC-11, TSC-12.
#[test]
fn the_catalog_says_whether_each_model_fits_and_pulls_only_after_a_yes() {
    let mut state = pictured(110, 26);
    assert!(
        press(&mut state, "p").is_empty(),
        "the catalog is built in: nothing is asked"
    );
    assert_eq!(state.view, View::Catalog);
    let fits: Vec<CatalogFit> = state
        .catalog_rows()
        .into_iter()
        .map(|row| row.fit)
        .collect();
    assert_eq!(
        fits,
        [
            CatalogFit::Now,
            CatalogFit::Here,
            CatalogFit::No,
            CatalogFit::No,
        ],
        "the largest loaded model is answering, so it is not counted as room"
    );
    state.status.loaded[0].in_flight = 0;
    assert_eq!(
        state.catalog_rows()[2].fit,
        CatalogFit::AfterAnUnload(vec!["gpt-oss:20b".to_string()])
    );
    assert!(press(&mut state, "\n").is_empty());
    assert_eq!(
        state.card,
        Card::Pull {
            name: "gemma4:e4b".to_string()
        }
    );
    assert!(press(&mut state, "\u{1b}").is_empty(), "Esc pulls nothing");
    assert_eq!(
        press(&mut state, "\ny"),
        [Request::Pull("gemma4:e4b".to_string())]
    );
    assert_eq!(state.pulls.len(), 2);

    state.status.allow_pull = false;
    press(&mut state, "jj\n");
    assert!(
        press(&mut state, "y").is_empty(),
        "a site without pulls sends nothing"
    );
    assert!(matches!(state.card, Card::Pull { .. }));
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

#[test]
fn a_catalog_model_that_is_here_opens_its_own_card() {
    let mut state = pictured(110, 26);
    press(&mut state, "pj");
    assert_eq!(state.catalog_rows()[1].fit, CatalogFit::Here);
    let requests = press(&mut state, "\n");
    assert_eq!(state.view, View::Models);
    assert_eq!(requests, [Request::Fit("lfm2.5-8b-a1b".to_string())]);
}

/// TSC-12: leaving while a pull runs is asked about once.
#[test]
fn quitting_during_a_pull_asks_and_stops_it_on_a_yes() {
    let mut state = pictured(110, 26);
    assert!(press(&mut state, "q").is_empty());
    assert_eq!(state.card, Card::LeaveWhilePulling);
    assert!(press(&mut state, "\u{1b}").is_empty());
    assert_eq!(state.card, Card::Resting);
    press(&mut state, "q");
    assert_eq!(
        press(&mut state, "y"),
        [
            Request::StopPull("gemma4:26b-a4b".to_string()),
            Request::Leave
        ]
    );

    let mut state = pictured(110, 26);
    state.pulls.clear();
    assert_eq!(press(&mut state, "q"), [Request::Leave]);
    assert_eq!(
        update(&mut state, Event::Key(Key::Interrupt)),
        [Request::Leave]
    );
}

#[test]
fn x_stops_the_selected_download_and_its_end_reads_the_store_again() {
    let mut state = pictured(110, 26);
    press(&mut state, "\t\t");
    assert_eq!(
        press(&mut state, "x"),
        [Request::StopPull("gemma4:26b-a4b".to_string())]
    );
    let requests = update(
        &mut state,
        Event::PullEnded {
            model: "gemma4:26b-a4b".to_string(),
            activity: Activity {
                verb: Verb::StopPulling,
                model: "gemma4:26b-a4b".to_string(),
                outcome: Outcome::Done,
                detail: String::new(),
            },
        },
    );
    assert_eq!(requests, [Request::ListModels]);
    assert!(state.pulls.is_empty());
    assert_eq!(state.activities[0].verb, Verb::StopPulling);
}

/// TSC-5, TSC-35.
#[test]
fn an_answer_a_second_later_gives_the_tokens_of_that_second_and_late_figures_show_their_age() {
    let mut state = pictured(110, 26);
    state.tokens_a_second.clear();
    let mut next = state.status.clone();
    next.loaded[0].answer_tokens = 38;
    update(&mut state, Event::Tick);
    assert!(update(&mut state, Event::Status(Ok(next.clone()))).is_empty());
    assert_eq!(state.tokens_a_second, [("gpt-oss:20b".to_string(), 38)]);
    assert_eq!(state.figures_age(), None);

    let unchanged = state.clone();
    update(&mut state, Event::Tick);
    update(&mut state, Event::Status(Ok(next.clone())));
    assert_eq!(
        state.tokens_a_second,
        [],
        "a model that wrote nothing has no speed"
    );
    assert_ne!(state, unchanged, "the clock moved");

    for _ in 0..4 {
        update(&mut state, Event::Tick);
    }
    assert_eq!(state.figures_age().map(|age| age.as_secs()), Some(4));
    update(&mut state, Event::Status(Ok(next)));
    assert_eq!(state.figures_age(), None);
}

#[test]
fn the_first_answer_of_the_service_asks_for_the_store_once() {
    let mut state = State::new(None, Vec::new(), 110, 26);
    assert_eq!(state.site, Site::NotAskedYet);
    assert!(update(&mut state, Event::Status(Err(Site::None))).is_empty());
    assert_eq!(state.site, Site::None);
    let status = pictured(110, 26).status;
    assert_eq!(
        update(&mut state, Event::Status(Ok(status.clone()))),
        [Request::ListModels]
    );
    assert!(update(&mut state, Event::Status(Ok(status))).is_empty());
    assert_eq!(press(&mut state, "r"), [Request::ListModels]);
    state.site = Site::ServiceStopped;
    assert_eq!(press(&mut state, "\n"), [Request::StartService]);
}

/// TSC-7: every key that does anything is named under `?`.
#[test]
fn no_key_acts_that_the_list_of_keys_does_not_name() {
    let named: Vec<&str> = EVERY_KEY
        .iter()
        .flat_map(|help| help.key.split(' '))
        .collect();
    let mut in_a_card = pictured(110, 26);
    press(&mut in_a_card, "j\n");
    let mut asking = pictured(110, 26);
    press(&mut asking, "p\n");
    let mut leaving = pictured(110, 26);
    press(&mut leaving, "q");
    let mut on_loaded = pictured(110, 26);
    press(&mut on_loaded, "\t");
    let mut on_activity = pictured(110, 26);
    press(&mut on_activity, "\t\t");
    let mut in_connections = pictured(110, 26);
    press(&mut in_connections, "n");
    let states = [
        pictured(110, 26),
        in_a_card,
        asking,
        leaving,
        on_loaded,
        on_activity,
        in_connections,
    ];
    for state in &states {
        for character in ' '..='~' {
            let mut after = state.clone();
            let requests = update(&mut after, Event::Key(Key::Character(character)));
            let acted = !requests.is_empty() || after != *state;
            let closes_a_card = state.card != Card::Resting && after.card == Card::Resting;
            if acted && !closes_a_card {
                assert!(
                    named.contains(&character.to_string().as_str()),
                    "{character:?} acts in {:?} and is not named",
                    state.card
                );
            }
        }
    }
}

/// TSC-23: beside its key, each action names a command that exists.
#[test]
fn every_command_named_beside_a_key_is_a_command_of_anet() {
    for help in &EVERY_KEY {
        if help.command.is_empty() {
            continue;
        }
        let command = help
            .command
            .split("anet ")
            .nth(1)
            .and_then(|after| after.split(' ').next())
            .unwrap_or_else(|| panic!("{} names a command of anet", help.command));
        assert!(
            crate::help::command(command).is_some(),
            "`{}` beside {} is no command",
            help.command,
            help.key
        );
    }
}
