//! What an answer its caller left leaves behind while the whole state is
//! stored for a chat that waits for a completion (specs/0176, RDO-4, and
//! specs/0172, FIM-55).

use super::waiting_chats_tests::{
    from_the_end_of, Going, Reading, Requests, LONGEST_CHAT, OWNERS, TAIL,
};
use super::*;
use crate::small_models::{model_with_template, SmallKind};

const WITH_SAVE_POINTS: [SmallKind; 2] = [SmallKind::Window, SmallKind::WindowAndRecurrent];

fn chat_of_the_longest(requests: &Requests<'_>) -> Reading {
    Reading {
        owner: OWNERS[0],
        tokens: requests.texts[0][..LONGEST_CHAT].to_vec(),
        message_end: LONGEST_CHAT - TAIL,
    }
}

fn up_to_its_message_end(chat: &Reading) -> Reading {
    Reading {
        tokens: chat.tokens[..chat.message_end].to_vec(),
        ..chat.clone()
    }
}

fn is_abandoned(requests: &mut Requests<'_>, chat: &Reading) {
    let abandoned = requests.starts(EntryKind::Chat, chat);
    assert!(requests.has_a_save_point_pending(abandoned));
    let going = Going {
        prefers_its_save_point: true,
        goes_on: false,
    };
    requests.leaves_as(abandoned, EntryKind::Chat, chat, going);
}

fn assert_both_go_on(requests: &mut Requests<'_>, waiting: RequestId, chat: &Reading) {
    let mut with_another_answer = chat.keys();
    with_another_answer[chat.message_end + 2] = PositionKey::Token(-1);
    assert_eq!(
        requests
            .bench
            .store
            .longest_prefix(chat.owner, &with_another_answer),
        chat.message_end as u32
    );
    assert_eq!(requests.goes_on_from(waiting, chat), from_the_end_of(chat));
}

#[test]
fn an_abandoned_answer_is_cut_beside_the_same_state_of_a_waiting_chat() {
    for kind in WITH_SAVE_POINTS {
        let model = model_with_template(kind, "");
        let mut requests = Requests::new(&model);
        let chat = chat_of_the_longest(&requests);
        let whole = requests.state_bytes(&chat);
        let cut = requests.state_bytes(&up_to_its_message_end(&chat));
        let save_point = requests.save_point_bytes(&chat);
        for limit in [whole + cut, 2 * (whole + save_point)] {
            requests.empty_the_store(limit, 4);
            let waiting = RequestId(requests.submitted);
            requests.submitted += 1;
            requests.leaves(waiting, EntryKind::Chat, &chat, true);
            is_abandoned(&mut requests, &chat);
            assert_both_go_on(&mut requests, waiting, &chat);
        }
    }
}

#[test]
fn an_abandoned_answer_adds_nothing_to_a_state_with_the_same_save_point() {
    for kind in WITH_SAVE_POINTS {
        let model = model_with_template(kind, "");
        let mut requests = Requests::new(&model);
        let chat = chat_of_the_longest(&requests);
        let whole = requests.state_bytes(&chat);
        let cut = requests.state_bytes(&up_to_its_message_end(&chat));
        let save_point = requests.save_point_bytes(&chat);
        requests.empty_the_store(whole + save_point + cut, 4);
        let waiting = requests.starts(EntryKind::Chat, &chat);
        assert!(requests.has_a_save_point_pending(waiting));
        requests.leaves(waiting, EntryKind::Chat, &chat, true);
        is_abandoned(&mut requests, &chat);
        assert_eq!(requests.bench.store.entry_count(), 1, "{kind:?}");
        assert_both_go_on(&mut requests, waiting, &chat);
    }
}
