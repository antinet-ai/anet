use super::*;
use anet_connections::Folder;
use std::path::PathBuf;

fn folders(names: &[&str]) -> BTreeMap<String, ConnectedSource> {
    names
        .iter()
        .map(|name| {
            let folder = Folder::new(PathBuf::from("/nowhere"));
            (name.to_string(), ConnectedSource::Folder(folder))
        })
        .collect()
}

fn offered_names(offer: &ToolOffer) -> Vec<String> {
    offer
        .definitions()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn few_tools_are_all_offered_and_none_searches_for_more() {
    let offer = ToolOffer::new(&folders(&["bills", "notes"]), "Hello", 8);
    assert_eq!(
        offered_names(&offer),
        ["bills_search", "bills_read", "notes_search", "notes_read"]
    );
}

#[test]
fn of_forty_tools_eight_are_offered_and_a_hidden_one_is_reached_by_searching() {
    let names: Vec<String> = (0..19)
        .map(|number| format!("shelf-{number:02}"))
        .chain(["recipes".to_string()])
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let question = "What does shelf 07 say about the lease?";
    let mut offer = ToolOffer::new(&folders(&names), question, 8);

    let first = offered_names(&offer);
    assert_eq!(first.len(), 8);
    assert_eq!(first.last().map(String::as_str), Some(FIND_TOOLS));
    assert!(first.contains(&"shelf-07_search".to_string()), "{first:?}");
    assert!(!first.contains(&"recipes_read".to_string()));
    // The next question of the conversation brings the same first one again.
    assert_eq!(
        ToolOffer::new(&folders(&names), question, 8).definitions(),
        offer.definitions()
    );

    assert!(offer.take_up("recipes_read").is_none());
    offer.take_up("shelf-07_search").unwrap();
    let found = offer.find_tools("recipes to cook");
    assert!(found.contains("recipes_read"), "{found}");
    let after = offered_names(&offer);
    assert_eq!(after.len(), 8);
    assert!(after.contains(&"shelf-07_search".to_string()), "{after:?}");
    assert_eq!(offer.take_up("recipes_read").unwrap().tool, "read");
}

#[test]
fn a_search_that_matches_nothing_changes_nothing() {
    let names: Vec<String> = (0..9).map(|number| format!("shelf-{number}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut offer = ToolOffer::new(&folders(&names), "Hello", 8);
    let before = offer.definitions();
    assert_eq!(
        offer.find_tools("zzz"),
        "No other tool matches these words."
    );
    assert_eq!(offer.definitions(), before);
}

#[test]
fn long_connection_names_give_tool_names_that_fit_and_stay_apart() {
    let one = format!("{}a", "x".repeat(63));
    let other = format!("{}b", "x".repeat(63));
    let offer = ToolOffer::new(&folders(&[&one, &other]), "Hello", 8);
    let names = offered_names(&offer);
    let different: std::collections::BTreeSet<&String> = names.iter().collect();
    assert_eq!(different.len(), 4, "{names:?}");
    assert!(names.iter().all(|name| name.len() <= MAX_TOOL_NAME_BYTES));
}
