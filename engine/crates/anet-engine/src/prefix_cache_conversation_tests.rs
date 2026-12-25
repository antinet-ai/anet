//! What the index knows of the conversations its states were made for
//! (specs/0176, RDO-3 to RDO-5, RDO-7 and RDO-12).

use super::*;

const OWNER: &str = "app-a";
const MONDAY: i64 = 1_000_000;
const TUESDAY: i64 = MONDAY + 86_400;
const QUESTION: &str = "[monday] rules of the house. where is the key?";
const OPENING: &str = " answer:";
const ANSWER: &str = " under the mat";

fn keys(text: &str) -> Vec<char> {
    text.chars().collect()
}

fn made_for(question: &str, rendered_at: i64) -> Keeping {
    let message_end = question.len() as u32;
    Keeping {
        rewind_position: Some(message_end),
        conversation: Some(ConversationMark {
            message_end,
            rendered_at,
        }),
        ..Keeping::chat()
    }
}

fn cache(continuation: Continuation) -> PrefixCache<char> {
    PrefixCache::new(10_000, 16, continuation)
}

fn answered(cache: &mut PrefixCache<char>, question: &str, rendered_at: i64) -> Storing {
    cache
        .keep(
            OWNER,
            keys(&format!("{question}{OPENING}{ANSWER}")),
            10,
            made_for(question, rendered_at),
        )
        .expect("the state is stored")
}

#[test]
fn a_prompt_belongs_to_a_conversation_whose_newest_message_it_holds() {
    for continuation in [Continuation::AtAnyPosition, Continuation::AtItsEndOnly] {
        let mut cache = cache(continuation);
        answered(&mut cache, QUESTION, MONDAY);

        let next_turn = format!("{QUESTION} the answer as another template writes it");
        assert!(cache.holds_the_conversation(OWNER, &keys(&next_turn)));
        assert!(!cache.holds_the_conversation("app-b", &keys(&next_turn)));
        let same_rules = format!("{} when is dinner?", &QUESTION[..30]);
        assert!(!cache.holds_the_conversation(OWNER, &keys(&same_rules)));
    }
}

#[test]
fn a_state_stored_on_the_way_belongs_to_no_conversation() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    cache
        .store(OWNER, keys(&QUESTION[..30]), 10)
        .expect("stored");

    assert!(!cache.holds_the_conversation(OWNER, &keys(QUESTION)));
    assert!(cache.conversation_times(OWNER).is_empty());
}

#[test]
fn a_state_that_ends_before_the_newest_message_does_belongs_to_no_conversation() {
    let mut cache = cache(Continuation::AtAnyPosition);
    cache
        .keep(OWNER, keys(&QUESTION[..30]), 10, made_for(QUESTION, MONDAY))
        .expect("stored");

    assert!(cache.conversation_times(OWNER).is_empty());
}

#[test]
fn the_time_of_the_conversation_used_last_comes_first() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    let on_tuesday = QUESTION.replace("monday", "tuesday");
    answered(&mut cache, QUESTION, MONDAY);
    answered(&mut cache, &on_tuesday, TUESDAY);
    assert_eq!(cache.conversation_times(OWNER), vec![TUESDAY, MONDAY]);

    cache
        .use_prefix(OWNER, &keys(&format!("{QUESTION} and the shed?")))
        .expect("the state of monday serves it");
    assert_eq!(cache.conversation_times(OWNER), vec![MONDAY, TUESDAY]);
    assert!(cache.conversation_times("app-b").is_empty());
}

#[test]
fn an_answer_is_held_as_computed_only_where_every_token_of_it_came_back() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    let nothing_tells = keys(QUESTION);
    assert!(cache.holds_the_answer_as_computed(OWNER, &nothing_tells));

    answered(&mut cache, QUESTION, MONDAY);
    let unchanged = format!("{QUESTION}{OPENING}{ANSWER} and the shed?");
    let changed = format!("{QUESTION}{OPENING} beneath the mat. and the shed?");
    let cut_short = format!("{QUESTION}{OPENING}");
    assert!(cache.holds_the_answer_as_computed(OWNER, &keys(&unchanged)));
    assert!(!cache.holds_the_answer_as_computed(OWNER, &keys(&changed)));
    assert!(!cache.holds_the_answer_as_computed(OWNER, &keys(&cut_short)));
}

#[test]
fn a_state_that_was_cut_still_tells_whether_its_answer_came_back() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    cache
        .keep_cut(
            OWNER,
            keys(QUESTION),
            keys(&format!("{OPENING}{ANSWER}")),
            10,
            made_for(QUESTION, MONDAY),
        )
        .expect("the state is stored");

    let unchanged = format!("{QUESTION}{OPENING}{ANSWER} and the shed?");
    let changed = format!("{QUESTION}{OPENING} beneath the mat. and the shed?");
    assert!(cache.holds_the_answer_as_computed(OWNER, &keys(&unchanged)));
    assert!(!cache.holds_the_answer_as_computed(OWNER, &keys(&changed)));
    assert_eq!(
        cache
            .longest_prefix(OWNER, &keys(&changed))
            .map(|prefix| prefix.positions),
        Some(QUESTION.len() as u32)
    );
}

#[test]
fn the_latest_message_a_prompt_holds_tells_of_its_answer() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    let second_question = format!("{QUESTION} beneath the mat. and the shed?");
    answered(&mut cache, QUESTION, MONDAY);
    answered(&mut cache, &second_question, MONDAY);

    let third = format!("{second_question}{OPENING}{ANSWER} thanks");
    assert!(cache.holds_the_answer_as_computed(OWNER, &keys(&third)));
}

#[test]
fn a_state_stored_again_as_a_conversations_becomes_one() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    cache.store(OWNER, keys(QUESTION), 10).expect("stored");
    let again = cache.keep_cut(
        OWNER,
        keys(QUESTION),
        keys(ANSWER),
        10,
        made_for(QUESTION, MONDAY),
    );

    assert_eq!(again, None, "its state is stored already");
    assert_eq!(cache.conversation_times(OWNER), vec![MONDAY]);
}

#[test]
fn a_parting_point_is_stored_only_where_it_saves_a_sixty_fourth_of_the_prompt() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    let shared = "s".repeat(640);
    cache
        .store(OWNER, keys(&format!("{shared}first")), 10)
        .expect("stored");
    let prompt = keys(&format!("{shared}{}", "x".repeat(640)));

    assert_eq!(cache.longest_shared_run(OWNER, &prompt), Some(640));
    assert_eq!(cache.fork_position(OWNER, &prompt, 0), Some(640));
    assert_eq!(cache.fork_position(OWNER, &prompt, 620), Some(640));
    assert_eq!(cache.fork_position(OWNER, &prompt, 621), None);
    assert_eq!(cache.fork_position(OWNER, &prompt, 700), None);
    assert_eq!(cache.longest_shared_run("app-b", &prompt), None);
}

#[test]
fn a_rewind_point_is_lent_to_a_sequence_that_holds_the_same_positions() {
    let mut cache = cache(Continuation::AtItsEndOnly);
    let storing = answered(&mut cache, QUESTION, MONDAY);
    let position = QUESTION.len() as u32;
    let same = keys(&format!("{QUESTION}{OPENING} beneath"));
    let mut other = same.clone();
    other[3] = 'x';

    assert_eq!(
        cache.rewind_point_at(OWNER, &same, position),
        Some(storing.handle)
    );
    assert_eq!(cache.rewind_point_at(OWNER, &same, position - 1), None);
    assert_eq!(cache.rewind_point_at(OWNER, &other, position), None);
    assert_eq!(cache.rewind_point_at("app-b", &same, position), None);
}
