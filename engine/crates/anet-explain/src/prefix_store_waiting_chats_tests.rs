//! Whether the prefix store keeps every state it said it can hold for chats
//! that wait for a completion, their own save points still pending
//! (specs/0172, FIM-32 and FIM-55). The states are real ones, so each chat
//! is seen to go on from where it was suspended.

use super::tests::{chat_of, StoreBench, SEQUENCE, STORE_LIMIT_BYTES};
use super::*;
use crate::shared_steps::{LogitsWanted, StepEntry};
use crate::small_models::{model_with_template, SmallKind};

const STORES_OF_EACH_MODEL: usize = 200;
pub(super) const OWNERS: [&str; 2] = ["a person", "another person"];
const SHORTEST_CHAT: usize = 40;
pub(super) const LONGEST_CHAT: usize = 130;
pub(super) const TAIL: usize = 10;

struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }
}

/// What a request reads.
#[derive(Debug, Clone)]
pub(super) struct Reading {
    pub(super) owner: &'static str,
    pub(super) tokens: Vec<i32>,
    /// Where its newest message ends and its save point is taken.
    pub(super) message_end: usize,
}

impl Reading {
    pub(super) fn keys(&self) -> Vec<PositionKey> {
        self.tokens
            .iter()
            .copied()
            .map(PositionKey::Token)
            .collect()
    }
}

/// How a request leaves its sequence.
pub(super) struct Going {
    pub(super) prefers_its_save_point: bool,
    pub(super) goes_on: bool,
}

pub(super) struct Requests<'model> {
    model: &'model Model,
    pub(super) bench: StoreBench<'model>,
    limit: u64,
    pub(super) submitted: u64,
    pub(super) texts: [Vec<i32>; 3],
    /// What requests left to a store that lends no room.
    left_without_lending: Vec<Reading>,
}

impl<'model> Requests<'model> {
    pub(super) fn new(model: &'model Model) -> Self {
        let bench = StoreBench::new(model, STORE_LIMIT_BYTES, 1);
        let texts = ["which dock is open? ", "a tray for letters. ", "kiln two. "].map(|text| {
            bench
                .context
                .tokens_of_text(&text.repeat(LONGEST_CHAT))
                .expect("the text is tokenized")
        });
        Self {
            model,
            bench,
            limit: STORE_LIMIT_BYTES,
            submitted: 0,
            texts,
            left_without_lending: Vec::new(),
        }
    }

    pub(super) fn empty_the_store(&mut self, limit: u64, entries: u32) {
        self.limit = limit;
        self.bench.store = PrefixStore::new(self.model, limit, entries).expect("the store");
        self.left_without_lending.clear();
    }

    /// Few texts and lengths, so that chats often hold one another or share
    /// a beginning.
    fn chat(&self, random: &mut Random) -> Reading {
        let length = SHORTEST_CHAT + 20 * random.below(5);
        let text = random.below(self.texts.len());
        let mut tokens = self.texts[text][..length].to_vec();
        if random.below(2) == 0 {
            let other = &self.texts[(text + 1 + random.below(2)) % self.texts.len()];
            tokens.extend_from_slice(&other[TAIL..2 * TAIL]);
        }
        Reading {
            owner: OWNERS[random.below(OWNERS.len())],
            message_end: tokens.len() - 4 * random.below(3),
            tokens,
        }
    }

    /// So short that it often fits the share completions have.
    fn completion(&self, random: &mut Random) -> Reading {
        let text = random.below(self.texts.len());
        let length = 20 + 5 * random.below(4);
        Reading {
            owner: OWNERS[random.below(OWNERS.len())],
            tokens: self.texts[text][..length].to_vec(),
            message_end: length - 1,
        }
    }

    fn read(&mut self, reading: &Reading, first: usize, end: usize) {
        if first == end {
            return;
        }
        self.bench
            .context
            .run_step(&[StepEntry {
                sequence: SEQUENCE,
                first_position: first as u32,
                tokens: &reading.tokens[first..end],
                logits: LogitsWanted::None,
            }])
            .expect("the tokens are read");
    }

    fn empty_the_sequence(&mut self) {
        self.bench
            .context
            .remove_from(SEQUENCE, 0)
            .expect("the sequence is emptied");
    }

    pub(super) fn state_bytes(&mut self, reading: &Reading) -> u64 {
        self.read(reading, 0, reading.message_end);
        self.read(reading, reading.message_end, reading.tokens.len());
        let bytes = self
            .bench
            .context
            .sequence_state_bytes(SEQUENCE)
            .expect("a size");
        self.empty_the_sequence();
        bytes
    }

    pub(super) fn save_point_bytes(&mut self, reading: &Reading) -> u64 {
        self.read(reading, 0, reading.message_end);
        let bytes = self
            .bench
            .context
            .rewind_point_bytes(SEQUENCE)
            .expect("a size");
        self.empty_the_sequence();
        bytes
    }

    /// A request reads up to its save point and takes it, where the store
    /// has room for it.
    pub(super) fn starts(&mut self, kind: EntryKind, reading: &Reading) -> RequestId {
        let request = RequestId(self.submitted);
        self.submitted += 1;
        self.read(reading, 0, reading.message_end);
        self.bench
            .store
            .save_rewind_point(
                request,
                Stored {
                    owner: reading.owner,
                    kind,
                },
                reading.message_end as u32,
                &self.bench.context,
                SEQUENCE,
            )
            .expect("no room is no error");
        self.empty_the_sequence();
        request
    }

    /// The request reads to its end and leaves its sequence to the store.
    pub(super) fn leaves(
        &mut self,
        request: RequestId,
        kind: EntryKind,
        reading: &Reading,
        goes_on: bool,
    ) {
        let going = Going {
            prefers_its_save_point: false,
            goes_on,
        };
        self.leaves_as(request, kind, reading, going);
    }

    pub(super) fn leaves_as(
        &mut self,
        request: RequestId,
        kind: EntryKind,
        reading: &Reading,
        going: Going,
    ) {
        self.read(reading, 0, reading.message_end);
        self.read(reading, reading.message_end, reading.tokens.len());
        self.bench
            .store
            .store_leaving(
                Leaving {
                    request,
                    stored: Stored {
                        owner: reading.owner,
                        kind,
                    },
                    keys: reading.keys(),
                    conversation: None,
                    prefers_its_save_point: going.prefers_its_save_point,
                    goes_on: going.goes_on,
                },
                &mut self.bench.context,
                SEQUENCE,
            )
            .expect("no room is no error");
        self.empty_the_sequence();
        self.bench
            .assert_within_limit(self.limit, &format!("{kind:?} {}", request.0));
        assert_eq!(
            self.bench.store.charged_bytes(),
            self.bench.store.held_bytes()
        );
        if self.bench.store.continuation == Continuation::AtItsEndOnly {
            self.left_without_lending.push(reading.clone());
            self.assert_nothing_is_borrowed();
        }
    }

    /// FIM-56: with save points of running and of waiting requests too.
    fn assert_nothing_is_borrowed(&self) {
        for left in &self.left_without_lending {
            let index = &self.bench.store.index;
            assert_eq!(
                index.longest_borrowed_prefix(left.owner, &left.keys(), 0),
                None
            );
        }
    }

    fn ends(&mut self, kind: EntryKind, reading: &Reading) {
        let request = self.starts(kind, reading);
        self.leaves(request, kind, reading, false);
    }

    /// Something that leaves the store in another state.
    fn something_happens(&mut self, random: &mut Random) {
        match random.below(5) {
            0 => {
                let completion = self.completion(random);
                self.ends(EntryKind::Completion, &completion);
            }
            1 => {
                let waiting = self.chat(random);
                let request = self.starts(EntryKind::Chat, &waiting);
                self.leaves(request, EntryKind::Chat, &waiting, true);
            }
            2 => {
                let running = self.chat(random);
                self.starts(EntryKind::Chat, &running);
            }
            3 => {
                let running = self.completion(random);
                self.starts(EntryKind::Completion, &running);
            }
            _ => {
                let chat = self.chat(random);
                self.ends(EntryKind::Chat, &chat);
            }
        }
    }

    fn can_hold_all(&mut self, chats: &[&Reading]) -> bool {
        let leaving: Vec<Suspending<'_, PositionKey>> = chats
            .iter()
            .map(|chat| Suspending {
                owner: chat.owner,
                keys: chat.keys(),
                bytes: self.state_bytes(chat),
            })
            .collect();
        self.bench.store.can_hold_all(&leaving)
    }

    pub(super) fn has_a_save_point_pending(&self, request: RequestId) -> bool {
        self.bench
            .store
            .pending_rewind_points
            .contains_key(&request)
    }

    /// Where `request`, which waited, goes on from. The token it had chosen
    /// is what it still has to read.
    pub(super) fn goes_on_from(&mut self, request: RequestId, reading: &Reading) -> Start {
        let mut keys = reading.keys();
        keys.push(PositionKey::Token(self.texts[0][1]));
        let start = self
            .bench
            .store
            .restore(
                chat_of(reading.owner),
                &keys,
                reading.tokens.len() as u32,
                &mut self.bench.context,
                SEQUENCE,
            )
            .expect("the sequence is filled or left empty");
        self.empty_the_sequence();
        self.bench
            .store
            .keep_holds_where(|waiting| waiting != request);
        start
    }
}

pub(super) fn from_the_end_of(reading: &Reading) -> Start {
    Start {
        positions: reading.tokens.len() as u32,
        restore_failed: false,
    }
}

/// What came up, so that the test is seen to try what it is for.
#[derive(Debug, Default)]
struct Tried {
    suspended: usize,
    several_together: usize,
    with_their_save_points: usize,
}

/// FIM-55: over random stores, whatever the store said it can hold is there
/// when the chat goes on, whatever ended or started meanwhile.
#[test]
fn every_chat_the_store_said_it_can_hold_goes_on_from_its_end() {
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    for kind in [
        SmallKind::Full,
        SmallKind::Window,
        SmallKind::WindowAndRecurrent,
    ] {
        let model = model_with_template(kind, "");
        let mut requests = Requests::new(&model);
        let longest = Reading {
            owner: OWNERS[0],
            tokens: requests.texts[0][..LONGEST_CHAT].to_vec(),
            message_end: LONGEST_CHAT,
        };
        let longest_state = requests.state_bytes(&longest);
        let mut tried = Tried::default();
        for store in 0..STORES_OF_EACH_MODEL {
            let limit = longest_state * (100 + random.below(400) as u64) / 100;
            requests.empty_the_store(limit, 1 + random.below(8) as u32);
            for _ in 0..random.below(8) {
                requests.something_happens(&mut random);
            }
            let leaving: Vec<(RequestId, Reading)> = (0..1 + random.below(3))
                .map(|_| {
                    let chat = requests.chat(&mut random);
                    (requests.starts(EntryKind::Chat, &chat), chat)
                })
                .collect();
            let chats: Vec<&Reading> = leaving.iter().map(|(_, chat)| chat).collect();
            if !requests.can_hold_all(&chats) {
                continue;
            }
            tried.suspended += 1;
            tried.several_together += usize::from(leaving.len() > 1);
            tried.with_their_save_points += usize::from(
                leaving
                    .iter()
                    .any(|(request, _)| requests.has_a_save_point_pending(*request)),
            );
            for (request, chat) in &leaving {
                requests.leaves(*request, EntryKind::Chat, chat, true);
            }
            for (request, chat) in &leaving {
                let completion = requests.completion(&mut random);
                requests.ends(EntryKind::Completion, &completion);
                let another = requests.chat(&mut random);
                requests.ends(EntryKind::Chat, &another);
                assert_eq!(
                    requests.goes_on_from(*request, chat),
                    from_the_end_of(chat),
                    "{kind:?}, store {store}: {chat:?} of {leaving:?}"
                );
            }
        }
        assert!(tried.suspended > STORES_OF_EACH_MODEL / 4, "{tried:?}");
        assert!(
            tried.several_together > STORES_OF_EACH_MODEL / 10,
            "{tried:?}"
        );
        assert_eq!(
            tried.with_their_save_points > STORES_OF_EACH_MODEL / 10,
            kind != SmallKind::Full,
            "{kind:?}: {tried:?}"
        );
    }
}

/// Two requests of one owner with the same conversation, suspended at the
/// same position one after the other. The second needs nothing stored, and
/// the state must stay for it when the first has gone on.
#[test]
fn a_state_that_two_waiting_chats_go_on_from_stays_for_both() {
    for kind in [SmallKind::Window, SmallKind::WindowAndRecurrent] {
        let model = model_with_template(kind, "");
        let mut requests = Requests::new(&model);
        let chat = Reading {
            owner: OWNERS[0],
            tokens: requests.texts[0][..LONGEST_CHAT].to_vec(),
            message_end: LONGEST_CHAT - 4,
        };
        let of_another = Reading {
            owner: OWNERS[1],
            tokens: requests.texts[1][..LONGEST_CHAT].to_vec(),
            message_end: LONGEST_CHAT - 4,
        };
        let limit = requests.state_bytes(&chat) + 2 * requests.save_point_bytes(&chat);
        requests.empty_the_store(limit, 4);

        let first = requests.starts(EntryKind::Chat, &chat);
        assert!(requests.can_hold_all(&[&chat]));
        requests.leaves(first, EntryKind::Chat, &chat, true);
        let second = requests.starts(EntryKind::Chat, &chat);
        assert!(requests.has_a_save_point_pending(second));
        assert!(requests.can_hold_all(&[&chat]));
        requests.leaves(second, EntryKind::Chat, &chat, true);

        assert_eq!(requests.goes_on_from(first, &chat), from_the_end_of(&chat));
        requests.ends(EntryKind::Chat, &of_another);
        assert_eq!(
            requests.goes_on_from(second, &chat),
            from_the_end_of(&chat),
            "{kind:?}: the state went although a request waits for it"
        );
    }
}
