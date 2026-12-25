//! The changes a site's answers prepared: kept for the person who asked, made on that person's yes
//! alone, taken back, and put in the security log (specs/0177).

use crate::errors::ServeError;
use anet_changes::{
    Beside, ChangeState, ChangeStore, ChangeSummary, DecisionError, Direction, Ending, NewChange,
    StoreFailure, StoreLimits, view,
};
use anet_connections::{ChangeFailure, PlaceState, Side};
use anet_trust::{
    AccessControl, Connection, LoggedChange, SecurityEventKind, Session, Sha256Digest, SiteKey,
};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

pub struct SiteChanges {
    access: Arc<AccessControl>,
    store: ChangeStore,
}

/// A change as its person is shown it.
pub struct ShownChange {
    pub summary: ChangeSummary,
    pub text: String,
}

/// The changes of one person, and the numbers of those that do not open, for
/// who manages the site's connections.
pub struct ListedChanges {
    pub changes: Vec<ChangeSummary>,
    pub damaged: Vec<u64>,
}

impl SiteChanges {
    pub(crate) fn open(
        access: Arc<AccessControl>,
        directory: &Path,
        site_key: &SiteKey,
    ) -> Result<Self, ServeError> {
        let store = ChangeStore::open(
            directory,
            site_key,
            Arc::clone(access.clock()),
            StoreLimits::default(),
        )?;
        let changes = Self { access, store };
        for number in changes.store.damaged() {
            tracing::warn!(
                number,
                "a stored change does not open; it was damaged or altered, and nothing is done \
                 with it"
            );
        }
        changes.settle_unfinished()?;
        changes.tidy()?;
        Ok(changes)
    }

    /// Whether an answer for this caller may prepare changes through this
    /// connection, which it may only where the caller could say yes to them.
    pub(crate) fn may_prepare(
        &self,
        session: &Session,
        name: &str,
        connection: &Connection,
    ) -> Result<bool, ServeError> {
        let Some(place) = connection.source.place().filter(|_| connection.may_change) else {
            return Ok(false);
        };
        let person = self.person(session)?;
        Ok(self.access.is_open_to_changes_of(&person, name, place)?)
    }

    /// How many changes wait for this caller, where no more may (CHG-20).
    pub(crate) fn too_many_waiting(&self, session: &Session) -> Result<Option<usize>, ServeError> {
        let person = self.person(session)?;
        match self.store.check_room_for(&person) {
            Ok(()) => Ok(None),
            Err(StoreFailure::TooManyWaiting(waiting)) => Ok(Some(waiting)),
            Err(failure) => Err(failure.into()),
        }
    }

    /// Whom a change this caller's answer prepares is kept for.
    pub(crate) fn person(&self, session: &Session) -> Result<String, ServeError> {
        Ok(self.access.pseudonym(session.principal())?)
    }

    /// Keeps a change until its person decides on it.
    pub(crate) fn keep(&self, new: NewChange) -> Result<ChangeSummary, ServeError> {
        let kept = self.store.prepare(new)?;
        if let Err(error) = self.record(SecurityEventKind::ChangePrepared, &kept) {
            self.let_go(&[kept.number])?;
            return Err(error);
        }
        Ok(kept)
    }

    /// Lets go of changes whose answer did not reach its end after all.
    pub(crate) fn let_go(&self, numbers: &[u64]) -> Result<(), ServeError> {
        let dropped = self
            .store
            .drop_waiting(|summary| numbers.contains(&summary.number))?;
        for dropped in dropped {
            self.record(SecurityEventKind::ChangeDropped, &dropped)?;
        }
        Ok(())
    }

    /// Whether `place` can be used: no change to it stopped half way, or how
    /// far it got is known now (CHG-24).
    pub(crate) fn is_settled_at(&self, place: &Path) -> Result<bool, ServeError> {
        if !self.store.is_unfinished_at(place) {
            return Ok(true);
        }
        self.settle_unfinished()?;
        Ok(!self.store.is_unfinished_at(place))
    }

    fn settle_unfinished(&self) -> Result<(), ServeError> {
        for (summary, direction) in self.store.settle_unfinished()? {
            let kind = match (&summary.state, direction) {
                (ChangeState::Made { .. }, Direction::Make) => SecurityEventKind::ChangeMade,
                (ChangeState::Ended { .. }, Direction::TakeBack) => {
                    SecurityEventKind::ChangeTakenBack
                }
                _ => SecurityEventKind::ChangeFailed,
            };
            self.record(kind, &summary)?;
        }
        Ok(())
    }

    /// Lets go of changes that nobody can decide on any more: too old, or
    /// through a connection that is not open to their person now (CHG-20,
    /// CHG-26, CHG-30).
    pub fn tidy(&self) -> Result<(), ServeError> {
        for expired in self.store.give_up_old()? {
            self.record(SecurityEventKind::ChangeExpired, &expired)?;
        }
        let mut closed = BTreeSet::new();
        let mut people = BTreeSet::new();
        for summary in self.store.summaries() {
            if summary.state == ChangeState::Waiting
                && !self.access.is_open_to_changes_of(
                    &summary.person,
                    &summary.connection,
                    &summary.place,
                )?
            {
                closed.insert(summary.number);
            }
            people.insert(summary.person);
        }
        // A change whose person was forgotten has no name any more.
        people.remove("");
        let mut gone = BTreeSet::new();
        for person in people {
            if !self.access.has_person(&person)? {
                gone.insert(person);
            }
        }
        let dropped = self
            .store
            .drop_waiting(|summary| closed.contains(&summary.number))?;
        for dropped in dropped {
            self.record(SecurityEventKind::ChangeDropped, &dropped)?;
        }
        if !gone.is_empty() {
            self.store.forget_people(|person| gone.contains(person))?;
        }
        Ok(())
    }

    /// The changes this caller's answers prepared, newest last.
    pub fn list(&self, session: &Session) -> Result<ListedChanges, ServeError> {
        self.tidy()?;
        let person = self.person(session)?;
        let mut changes = Vec::new();
        for summary in self.store.summaries() {
            if summary.person == person && self.is_open_to(session, &summary)? {
                changes.push(summary);
            }
        }
        // No connection has an empty place, so this asks who may manage them.
        let manages = self
            .access
            .may_decide_on_change(session, "", Path::new(""))?;
        Ok(ListedChanges {
            changes,
            damaged: if manages {
                self.store.damaged()
            } else {
                Vec::new()
            },
        })
    }

    fn is_open_to(&self, session: &Session, summary: &ChangeSummary) -> Result<bool, ServeError> {
        if matches!(summary.state, ChangeState::Ended { .. }) {
            return Ok(true);
        }
        Ok(self
            .access
            .may_decide_on_change(session, &summary.connection, &summary.place)?)
    }

    /// The caller's own change of that number. Another's is answered as if
    /// there were none (CHG-18).
    fn own(&self, session: &Session, number: u64) -> Result<ChangeSummary, ServeError> {
        self.tidy()?;
        let person = self.person(session)?;
        let summary = self
            .store
            .summary(number)
            .filter(|summary| summary.person == person)
            .ok_or(DecisionError::Unknown(number))?;
        if !matches!(summary.state, ChangeState::Ended { .. }) {
            self.access
                .authorize_change(session, &summary.connection, &summary.place)?;
        }
        Ok(summary)
    }

    /// The whole change as it would be made or taken back. One that was made
    /// only in part is shown with what is in which state.
    pub fn show(
        &self,
        session: &Session,
        number: u64,
        direction: Direction,
    ) -> Result<ShownChange, ServeError> {
        let summary = self.own(session, number)?;
        let has_that_way = matches!(
            (&summary.state, direction),
            (ChangeState::Waiting, Direction::Make)
                | (ChangeState::Made { .. }, Direction::TakeBack)
                | (ChangeState::Mixed { .. }, _)
        );
        let record = self.store.record(number)?;
        let beside = Beside {
            person: session.principal().to_string(),
            overlapping: match direction {
                Direction::Make => self.store.waiting_that_overlap(&summary),
                Direction::TakeBack => Vec::new(),
            },
        };
        let text = view(&record, direction, &beside)
            .filter(|_| has_that_way)
            .ok_or_else(|| wrong_state(&summary))?;
        let text = match &summary.state {
            ChangeState::Mixed { places, .. } => format!("{}\n\n{text}", half_made(places)),
            _ => text,
        };
        Ok(ShownChange { summary, text })
    }

    pub fn decline(
        &self,
        session: &Session,
        number: u64,
        digest: Sha256Digest,
    ) -> Result<ChangeSummary, ServeError> {
        self.own(session, number)?;
        let declined = self.store.decline(number, digest)?;
        self.record(SecurityEventKind::ChangeDeclined, &declined)?;
        Ok(declined)
    }

    /// Makes a change its person said yes to, as it was shown under `digest`.
    pub fn make(
        &self,
        session: &Session,
        number: u64,
        digest: Sha256Digest,
    ) -> Result<ChangeSummary, ServeError> {
        let summary = self.own(session, number)?;
        if summary.state != ChangeState::Waiting {
            return Err(wrong_state(&summary).into());
        }
        if summary.digest != digest {
            return Err(DecisionError::OtherDigest(number).into());
        }
        let overlapping = self.store.waiting_that_overlap(&summary);
        self.record(SecurityEventKind::ChangeApproved, &summary)?;
        let made = self.carry_out(&summary, Direction::Make)?;
        self.record(SecurityEventKind::ChangeMade, &made)?;
        for ended in self.store.end_as_out_of_date(&overlapping)? {
            self.record(SecurityEventKind::ChangeOutOfDate, &ended)?;
        }
        Ok(made)
    }

    pub fn take_back(
        &self,
        session: &Session,
        number: u64,
        digest: Sha256Digest,
    ) -> Result<ChangeSummary, ServeError> {
        let summary = self.own(session, number)?;
        if summary.digest != digest {
            return Err(DecisionError::OtherDigest(number).into());
        }
        let taken_back = self.carry_out(&summary, Direction::TakeBack)?;
        self.record(SecurityEventKind::ChangeTakenBack, &taken_back)?;
        Ok(taken_back)
    }

    fn carry_out(
        &self,
        summary: &ChangeSummary,
        direction: Direction,
    ) -> Result<ChangeSummary, ServeError> {
        let outcome = self
            .store
            .carry_out(summary.number, summary.digest, direction);
        if let Err(DecisionError::NotMade(failure)) = &outcome {
            let kind = match failure {
                ChangeFailure::OutOfDate { .. } => SecurityEventKind::ChangeOutOfDate,
                ChangeFailure::Failed { .. } | ChangeFailure::Mixed(_) => {
                    SecurityEventKind::ChangeFailed
                }
            };
            self.record(kind, summary)?;
        }
        Ok(outcome?)
    }

    fn record(&self, kind: SecurityEventKind, summary: &ChangeSummary) -> Result<(), ServeError> {
        self.access.record_connection_change_of(
            kind,
            &LoggedChange {
                person: &summary.person,
                connection: &summary.connection,
                number: summary.number,
                digest: summary.digest,
                count: summary.count,
            },
        )?;
        Ok(())
    }
}

fn wrong_state(summary: &ChangeSummary) -> DecisionError {
    DecisionError::WrongState {
        number: summary.number,
        state: summary.state.clone(),
    }
}

fn half_made(places: &[PlaceState]) -> String {
    let mut lines = vec![
        "This was made only in part, since another program wrote there while anet was stopped. \
         Nothing more is done with it. What is shown below is kept so that you can put it right."
            .to_string(),
    ];
    lines.extend(places.iter().map(|place| {
        let state = match place.side {
            Side::Before => "is as it was before",
            Side::After => "is changed",
            Side::Neither => "was written by another program",
        };
        format!("  {} {state}", anet_changes::visible(&place.place))
    }));
    lines.join("\n")
}

/// What a listed change is, in one word for programs.
pub(crate) fn state_name(state: &ChangeState) -> &'static str {
    match state {
        ChangeState::Waiting => "waiting",
        ChangeState::BeingMade | ChangeState::BeingTakenBack { .. } => "unfinished",
        ChangeState::Made { .. } => "made",
        ChangeState::Mixed { .. } => "made_in_part",
        ChangeState::Ended { how, .. } => match how {
            Ending::Declined => "declined",
            Ending::Expired => "expired",
            Ending::OutOfDate => "out_of_date",
            Ending::TakenBack => "taken_back",
            Ending::Dropped => "dropped",
            Ending::TooOldToTakeBack => "made_long_ago",
        },
    }
}
