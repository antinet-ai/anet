use super::*;
use anet_connections::{FileChange, FolderChange};
use anet_test_support::private_temp_dir;
use chrono::TimeDelta;

struct TestClock(Mutex<DateTime<Utc>>);

impl TestClock {
    fn pass(&self, time: TimeDelta) {
        *self.0.lock().unwrap() += time;
    }
}

impl Clock for TestClock {
    fn now(&self) -> DateTime<Utc> {
        *self.0.lock().unwrap()
    }
}

struct Site {
    home: tempfile::TempDir,
    clock: Arc<TestClock>,
    limits: StoreLimits,
}

impl Site {
    fn new() -> Self {
        let home = private_temp_dir();
        fs::create_dir(home.path().join("notes")).unwrap();
        fs::write(home.path().join("notes/a.txt"), "one").unwrap();
        fs::write(home.path().join("notes/b.txt"), "one").unwrap();
        Self {
            home,
            clock: Arc::new(TestClock(Mutex::new(DateTime::UNIX_EPOCH))),
            limits: StoreLimits::default(),
        }
    }

    fn open(&self) -> ChangeStore {
        ChangeStore::open(
            &self.home.path().join("changes"),
            &SiteKey::from_bytes([7; 32]),
            Arc::clone(&self.clock) as Arc<dyn Clock>,
            self.limits,
        )
        .unwrap()
    }

    fn notes(&self) -> PathBuf {
        fs::canonicalize(self.home.path().join("notes")).unwrap()
    }

    fn text(&self, name: &str) -> String {
        fs::read_to_string(self.notes().join(name)).unwrap()
    }

    fn stored(&self, number: u64) -> PathBuf {
        self.home.path().join(format!("changes/{number}.change"))
    }

    fn change(&self, person: &str, file: &str, before: &str, after: &str) -> NewChange {
        NewChange {
            person: person.to_string(),
            connection: "notes".to_string(),
            place: self.notes(),
            read_before: Vec::new(),
            change: SourceChange::Folder(FolderChange {
                files: vec![FileChange {
                    file: file.to_string(),
                    before: Some(before.to_string()),
                    after: Some(after.to_string()),
                }],
            }),
        }
    }
}

fn state(store: &ChangeStore, number: u64) -> ChangeState {
    store.summary(number).unwrap().state
}

fn ending(store: &ChangeStore, number: u64) -> Ending {
    match state(store, number) {
        ChangeState::Ended { how, .. } => how,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_change_waits_through_a_restart_is_made_once_and_taken_back() {
    let site = Site::new();
    let prepared = site
        .open()
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    let store = site.open();
    assert_eq!(site.text("a.txt"), "one");
    store
        .carry_out(1, prepared.digest, Direction::Make)
        .unwrap();
    assert_eq!(site.text("a.txt"), "two");
    assert!(matches!(
        store.carry_out(1, prepared.digest, Direction::Make),
        Err(DecisionError::WrongState { number: 1, .. })
    ));
    let store = site.open();
    store
        .carry_out(1, prepared.digest, Direction::TakeBack)
        .unwrap();
    assert_eq!(site.text("a.txt"), "one");
    assert_eq!(ending(&store, 1), Ending::TakenBack);
}

#[test]
fn two_yeses_at_once_make_a_change_once() {
    let site = Site::new();
    let store = site.open();
    let digest = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap()
        .digest;
    let made = std::thread::scope(|scope| {
        let yes = || scope.spawn(|| store.carry_out(1, digest, Direction::Make).is_ok());
        let yeses = [yes(), yes(), yes()];
        yeses.map(|yes| yes.join().unwrap())
    });
    assert_eq!(made.iter().filter(|&&is_made| is_made).count(), 1);
}

#[test]
fn a_yes_to_something_else_makes_nothing() {
    let site = Site::new();
    let store = site.open();
    store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    let other = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    assert!(matches!(
        store.carry_out(1, other.digest, Direction::Make),
        Err(DecisionError::OtherDigest(1))
    ));
    assert!(matches!(
        store.carry_out(9, other.digest, Direction::Make),
        Err(DecisionError::Unknown(9))
    ));
    assert_eq!(site.text("a.txt"), "one");
}

#[test]
fn a_change_whose_file_was_edited_is_out_of_date() {
    let site = Site::new();
    let store = site.open();
    let digest = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap()
        .digest;
    fs::write(site.notes().join("a.txt"), "mine").unwrap();
    assert!(matches!(
        store.carry_out(1, digest, Direction::Make),
        Err(DecisionError::NotMade(ChangeFailure::OutOfDate { .. }))
    ));
    assert_eq!(ending(&store, 1), Ending::OutOfDate);
    assert_eq!(site.text("a.txt"), "mine");
}

#[test]
fn undo_waits_until_the_file_is_as_the_change_left_it() {
    let site = Site::new();
    let store = site.open();
    let digest = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap()
        .digest;
    store.carry_out(1, digest, Direction::Make).unwrap();
    fs::write(site.notes().join("a.txt"), "three").unwrap();
    store.carry_out(1, digest, Direction::TakeBack).unwrap_err();
    assert_eq!(site.text("a.txt"), "three");
    fs::write(site.notes().join("a.txt"), "two").unwrap();
    store.carry_out(1, digest, Direction::TakeBack).unwrap();
    assert_eq!(site.text("a.txt"), "one");
}

#[test]
fn a_change_that_stopped_half_way_is_settled_at_the_next_start() {
    for (text, expected) in [("one", "waiting"), ("two", "made"), ("mine", "mixed")] {
        let site = Site::new();
        let store = site.open();
        store
            .prepare(site.change("ada", "a.txt", "one", "two"))
            .unwrap();
        let mut record = store.record(1).unwrap();
        record.summary.state = ChangeState::BeingMade;
        store.write(&mut store.entries(), &record).unwrap();
        fs::write(site.notes().join("a.txt"), text).unwrap();
        let store = site.open();
        assert!(store.is_unfinished_at(&site.notes()));
        assert_eq!(store.settle_unfinished().unwrap().len(), 1);
        assert!(!store.is_unfinished_at(&site.notes()));
        let is_expected = match state(&store, 1) {
            ChangeState::Waiting => expected == "waiting",
            ChangeState::Made { .. } => expected == "made",
            ChangeState::Mixed { .. } => expected == "mixed",
            _ => false,
        };
        assert!(is_expected, "{text}: {:?}", state(&store, 1));
        assert_eq!(site.text("a.txt"), text);
    }
}

#[test]
fn a_damaged_or_swapped_change_is_refused_and_the_others_stay() {
    let site = Site::new();
    let store = site.open();
    for _ in 0..3 {
        store
            .prepare(site.change("ada", "a.txt", "one", "two"))
            .unwrap();
    }
    fs::copy(site.stored(1), site.stored(2)).unwrap();
    fs::write(site.stored(3), "x").unwrap();
    let store = site.open();
    let mut damaged = store.damaged();
    damaged.sort_unstable();
    assert_eq!(damaged, [2, 3]);
    assert_eq!(state(&store, 1), ChangeState::Waiting);
    let next = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    assert_eq!(next.number, 4);
}

#[test]
fn a_change_that_is_damaged_later_stops_no_other() {
    let site = Site::new();
    let store = site.open();
    for file in ["a.txt", "b.txt"] {
        store
            .prepare(site.change("ada", file, "one", "two"))
            .unwrap();
    }
    fs::write(site.stored(1), "x").unwrap();
    site.clock.pass(TimeDelta::days(7));
    let expired = store.give_up_old().unwrap();
    assert_eq!(expired.len(), 1);
    assert_eq!(expired[0].number, 2);
    assert_eq!(store.damaged(), [1]);
    assert_eq!(store.summary(1), None);
}

#[test]
fn nothing_of_a_change_is_readable_in_the_store() {
    let site = Site::new();
    let store = site.open();
    store
        .prepare(site.change("ada", "a.txt", "one", "MARKED"))
        .unwrap();
    let stored = fs::read(site.stored(1)).unwrap();
    for hidden in ["MARKED", "a.txt", "notes", "ada"] {
        assert!(
            !stored
                .windows(hidden.len())
                .any(|window| window == hidden.as_bytes())
        );
    }
}

#[test]
fn changes_expire_undo_ends_and_no_number_is_given_twice() {
    let site = Site::new();
    let store = site.open();
    let digest = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap()
        .digest;
    store.carry_out(1, digest, Direction::Make).unwrap();
    store
        .prepare(site.change("ada", "b.txt", "one", "two"))
        .unwrap();
    site.clock.pass(TimeDelta::days(7) - TimeDelta::seconds(1));
    assert_eq!(store.give_up_old().unwrap(), []);
    site.clock.pass(TimeDelta::seconds(1));
    let expired = store.give_up_old().unwrap();
    assert_eq!(
        expired.iter().map(|one| one.number).collect::<Vec<_>>(),
        [2]
    );
    site.clock.pass(TimeDelta::days(23));
    store.give_up_old().unwrap();
    assert_eq!(ending(&store, 1), Ending::TooOldToTakeBack);
    assert!(store.record(1).unwrap().change.is_none());
    site.clock.pass(TimeDelta::days(60));
    store.give_up_old().unwrap();
    assert_eq!(store.summary(1), None);
    let next = site
        .open()
        .prepare(site.change("ada", "b.txt", "one", "two"))
        .unwrap();
    assert_eq!(next.number, 3);
}

#[test]
fn the_oldest_undo_goes_first_where_there_are_too_many() {
    let mut site = Site::new();
    let prepare = |file| {
        let store = site.open();
        let prepared = store.prepare(site.change("ada", file, "one", "two"));
        prepared.unwrap().digest
    };
    let digests = [prepare("a.txt"), prepare("b.txt")];
    // Room for one of them, and the change prepared first is made last.
    site.limits.undo_bytes = fs::metadata(site.stored(1)).unwrap().len() * 3 / 2;
    let store = site.open();
    for number in [2, 1] {
        let digest = digests[number as usize - 1];
        store.carry_out(number, digest, Direction::Make).unwrap();
        site.clock.pass(TimeDelta::seconds(1));
    }
    store.give_up_old().unwrap();
    assert_eq!(ending(&store, 2), Ending::TooOldToTakeBack);
    assert!(matches!(state(&store, 1), ChangeState::Made { .. }));
    assert_eq!(site.text("b.txt"), "two");
}

#[test]
fn one_person_has_a_largest_number_of_waiting_changes() {
    let mut site = Site::new();
    site.limits.waiting_for_one_person = 2;
    let store = site.open();
    let prepare = |person| store.prepare(site.change(person, "a.txt", "one", "two"));
    let first = prepare("ada").unwrap();
    prepare("ada").unwrap();
    assert!(matches!(
        prepare("ada"),
        Err(StoreFailure::TooManyWaiting(2))
    ));
    prepare("ben").unwrap();
    store.decline(1, first.digest).unwrap();
    prepare("ada").unwrap();
}

#[test]
fn changes_of_one_person_to_one_file_know_of_each_other() {
    let site = Site::new();
    let store = site.open();
    let first = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    let second = store
        .prepare(site.change("ada", "a.txt", "one", "three"))
        .unwrap();
    store
        .prepare(site.change("ada", "b.txt", "one", "two"))
        .unwrap();
    store
        .prepare(site.change("ben", "a.txt", "one", "two"))
        .unwrap();
    assert_eq!(store.waiting_that_overlap(&first), [2]);
    store.carry_out(1, first.digest, Direction::Make).unwrap();
    store
        .carry_out(2, second.digest, Direction::Make)
        .unwrap_err();
    assert_eq!(ending(&store, 2), Ending::OutOfDate);
}

#[test]
fn dropped_changes_and_people_who_left_leave_nothing() {
    let site = Site::new();
    let store = site.open();
    let made = store
        .prepare(site.change("ada", "a.txt", "one", "two"))
        .unwrap();
    store.carry_out(1, made.digest, Direction::Make).unwrap();
    store
        .prepare(site.change("ada", "b.txt", "one", "two"))
        .unwrap();
    store
        .prepare(site.change("ben", "b.txt", "one", "two"))
        .unwrap();
    let dropped = store.drop_waiting(|change| change.person == "ben").unwrap();
    assert_eq!(dropped[0].number, 3);
    store
        .forget_people(|person| ["ada", "ben"].contains(&person))
        .unwrap();
    for number in 1..=3 {
        assert_eq!(ending(&store, number), Ending::Dropped);
        assert!(store.record(number).unwrap().change.is_none());
        assert_eq!(store.summary(number).unwrap().person, "");
    }
}

#[test]
fn a_change_through_an_inner_folder_is_known_of() {
    let site = Site::new();
    fs::create_dir(site.notes().join("inner")).unwrap();
    fs::write(site.notes().join("inner/c.txt"), "one").unwrap();
    let store = site.open();
    let outer = store
        .prepare(site.change("ada", "inner/c.txt", "one", "two"))
        .unwrap();
    let mut inner = site.change("ada", "c.txt", "one", "three");
    inner.place = site.notes().join("inner");
    store.prepare(inner).unwrap();
    assert_eq!(store.waiting_that_overlap(&outer), [2]);
}
