//! The sealed store of changes, and the one place that makes them (specs/0177).

use crate::failures::{DecisionError, StoreFailure};
use crate::limits::StoreLimits;
use crate::record::{ChangeRecord, ChangeState, ChangeSummary, Ending, FORMAT_VERSION, NewChange};
use anet_connections::{ChangeFailure, Settled, SourceChange};
use anet_records::sealing;
use anet_trust::store::{
    TEMPORARY_SUFFIX, create_private_directory_if_missing, open_private_directory,
    write_private_file,
};
use anet_trust::{Clock, Sha256Digest, SiteKey};
use aws_lc_rs::aead::LessSafeKey;
use chrono::{DateTime, TimeDelta, Utc};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const KEY_INFO: &[u8] = b"anet changes v1";
const FILE_ENDING: &str = ".change";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Make,
    TakeBack,
}

pub struct ChangeStore {
    directory: PathBuf,
    key: LessSafeKey,
    limits: StoreLimits,
    clock: Arc<dyn Clock>,
    entries: Mutex<Entries>,
    /// Held while a change is made or taken back, so that each is made once
    /// and no two are made at a time.
    making: Mutex<()>,
}

#[derive(Default)]
struct Entries {
    changes: BTreeMap<u64, Entry>,
    damaged: Vec<u64>,
}

struct Entry {
    summary: ChangeSummary,
    stored_bytes: u64,
}

impl Entries {
    fn next_number(&self) -> u64 {
        let last = self.changes.keys().chain(&self.damaged).max();
        last.map_or(1, |last| last + 1)
    }
}

impl ChangeStore {
    pub fn open(
        directory: &Path,
        site_key: &SiteKey,
        clock: Arc<dyn Clock>,
        limits: StoreLimits,
    ) -> Result<Self, StoreFailure> {
        create_private_directory_if_missing(directory)?;
        let store = Self {
            directory: open_private_directory(directory)?,
            key: site_key.derive_aead_key(KEY_INFO)?,
            limits,
            clock,
            entries: Mutex::default(),
            making: Mutex::default(),
        };
        let entries = store.read_all()?;
        *store.entries() = entries;
        Ok(store)
    }

    fn read_all(&self) -> Result<Entries, StoreFailure> {
        let unreadable = |source| StoreFailure::Unreadable {
            path: self.directory.clone(),
            source,
        };
        let mut entries = Entries::default();
        for file in fs::read_dir(&self.directory).map_err(unreadable)? {
            let file = file.map_err(unreadable)?;
            let Ok(name) = file.file_name().into_string() else {
                continue;
            };
            if name.ends_with(TEMPORARY_SUFFIX) {
                fs::remove_file(file.path()).map_err(unreadable)?;
                continue;
            }
            let Some(number) = name
                .strip_suffix(FILE_ENDING)
                .and_then(|number| number.parse().ok())
            else {
                continue;
            };
            match self.read(number) {
                Ok((record, stored_bytes)) => {
                    entries.changes.insert(
                        number,
                        Entry {
                            summary: record.summary,
                            stored_bytes,
                        },
                    );
                }
                Err(StoreFailure::Damaged(number)) => entries.damaged.push(number),
                Err(failure) => return Err(failure),
            }
        }
        Ok(entries)
    }

    /// Keeps a change until its person decides. Only whole changes are kept,
    /// so an answer that ended early left nothing here.
    pub fn prepare(&self, new: NewChange) -> Result<ChangeSummary, StoreFailure> {
        let mut entries = self.entries();
        self.check_room(&entries, &new.person)?;
        let record = ChangeRecord::new(entries.next_number(), self.clock.now(), new);
        self.write(&mut entries, &record)?;
        Ok(record.summary)
    }

    /// Fails where as many changes wait for this person as may (CHG-20).
    pub fn check_room_for(&self, person: &str) -> Result<(), StoreFailure> {
        self.check_room(&self.entries(), person)
    }

    fn check_room(&self, entries: &Entries, person: &str) -> Result<(), StoreFailure> {
        let waiting = entries
            .changes
            .values()
            .filter(|entry| {
                entry.summary.person == person && entry.summary.state == ChangeState::Waiting
            })
            .count();
        if waiting >= self.limits.waiting_for_one_person {
            return Err(StoreFailure::TooManyWaiting(waiting));
        }
        Ok(())
    }

    pub fn summaries(&self) -> Vec<ChangeSummary> {
        self.entries()
            .changes
            .values()
            .map(|entry| entry.summary.clone())
            .collect()
    }

    /// The numbers of stored changes that do not open.
    pub fn damaged(&self) -> Vec<u64> {
        self.entries().damaged.clone()
    }

    pub fn summary(&self, number: u64) -> Option<ChangeSummary> {
        let entries = self.entries();
        entries
            .changes
            .get(&number)
            .map(|entry| entry.summary.clone())
    }

    pub fn record(&self, number: u64) -> Result<ChangeRecord, DecisionError> {
        if self.summary(number).is_none() {
            return Err(DecisionError::Unknown(number));
        }
        Ok(self.read(number)?.0)
    }

    /// The other waiting changes of the same person that touch a file or row
    /// this one touches (CHG-20).
    pub fn waiting_that_overlap(&self, summary: &ChangeSummary) -> Vec<u64> {
        self.entries()
            .changes
            .values()
            .map(|entry| &entry.summary)
            .filter(|other| {
                other.state == ChangeState::Waiting
                    && other.person == summary.person
                    && other.overlaps(summary)
            })
            .map(|other| other.number)
            .collect()
    }

    pub fn decline(
        &self,
        number: u64,
        digest: Sha256Digest,
    ) -> Result<ChangeSummary, DecisionError> {
        let _making = self.hold_making();
        let mut record = self.checked(number, digest, |state| *state == ChangeState::Waiting)?;
        record.end(self.clock.now(), Ending::Declined);
        self.write(&mut self.entries(), &record)?;
        Ok(record.summary)
    }

    /// Makes the stored change, or takes a made one back, at most once and
    /// only where `digest` is that of the change as it was shown (CHG-17).
    pub fn carry_out(
        &self,
        number: u64,
        digest: Sha256Digest,
        direction: Direction,
    ) -> Result<ChangeSummary, DecisionError> {
        let _making = self.hold_making();
        let mut record = self.checked(number, digest, |state| match direction {
            Direction::Make => *state == ChangeState::Waiting,
            Direction::TakeBack => matches!(state, ChangeState::Made { .. }),
        })?;
        let before = record.summary.state.clone();
        let change = stored_change(&record)?.clone();
        let place = record.summary.place.clone();
        if fs::canonicalize(&place).ok().as_ref() != Some(&place) {
            return Err(DecisionError::LeadsElsewhere);
        }
        record.summary.state = match &before {
            ChangeState::Made { at } => ChangeState::BeingTakenBack { made_at: *at },
            _ => ChangeState::BeingMade,
        };
        self.write(&mut self.entries(), &record)?;
        let (change, mark) = directed(&change, number, direction);
        let outcome = change.make(&place, &mark);
        let now = self.clock.now();
        match &outcome {
            Ok(()) => finish(&mut record, now, direction),
            // Undo stays on offer, since the file may come back to the state it needs.
            Err(ChangeFailure::OutOfDate { .. }) if direction == Direction::Make => {
                record.end(now, Ending::OutOfDate);
            }
            Err(ChangeFailure::OutOfDate { .. } | ChangeFailure::Failed(_)) => {
                record.summary.state = before;
            }
            Err(ChangeFailure::Mixed(places)) => {
                record.summary.state = ChangeState::Mixed {
                    at: now,
                    places: places.clone(),
                };
            }
        }
        self.write(&mut self.entries(), &record)?;
        outcome.map_err(DecisionError::NotMade)?;
        Ok(record.summary)
    }

    /// Finds out how far the changes got that were being made when the engine
    /// stopped, and answers those it could settle, with what was being done
    /// (CHG-24).
    pub fn settle_unfinished(&self) -> Result<Vec<(ChangeSummary, Direction)>, StoreFailure> {
        let _making = self.hold_making();
        let unfinished: Vec<u64> = self
            .summaries()
            .into_iter()
            .filter(|summary| summary.state.is_unfinished())
            .map(|summary| summary.number)
            .collect();
        let mut settled = Vec::new();
        for number in unfinished {
            let (mut record, _) = self.read(number)?;
            let (direction, unmade) = match record.summary.state.clone() {
                ChangeState::BeingTakenBack { made_at } => {
                    (Direction::TakeBack, ChangeState::Made { at: made_at })
                }
                _ => (Direction::Make, ChangeState::Waiting),
            };
            let (change, mark) = directed(stored_change(&record)?, number, direction);
            let now = self.clock.now();
            match change.settle(&record.summary.place, &mark) {
                Settled::Made => finish(&mut record, now, direction),
                Settled::NotMade => record.summary.state = unmade,
                Settled::Mixed(places) => {
                    record.summary.state = ChangeState::Mixed { at: now, places };
                }
                Settled::NotReachable => continue,
            }
            self.write(&mut self.entries(), &record)?;
            settled.push((record.summary, direction));
        }
        Ok(settled)
    }

    /// Ends waiting changes that touch what has just been changed (CHG-20).
    pub fn end_as_out_of_date(&self, numbers: &[u64]) -> Result<Vec<ChangeSummary>, StoreFailure> {
        self.end_waiting(Ending::OutOfDate, |summary| {
            numbers.contains(&summary.number)
        })
    }

    /// Whether a change to `place` stopped half way and is not settled.
    pub fn is_unfinished_at(&self, place: &Path) -> bool {
        self.entries()
            .changes
            .values()
            .any(|entry| entry.summary.place == place && entry.summary.state.is_unfinished())
    }

    /// Lets go of what has been kept long enough, and answers the changes
    /// that waited in vain (CHG-20, CHG-26).
    pub fn give_up_old(&self) -> Result<Vec<ChangeSummary>, StoreFailure> {
        let _making = self.hold_making();
        let now = self.clock.now();
        let is_older = |at: DateTime<Utc>, than: TimeDelta| now.signed_duration_since(at) >= than;
        let last = self.entries().changes.keys().max().copied();
        let mut kept_bytes = 0;
        let mut given_up = Vec::new();
        for summary in self.summaries().into_iter().rev() {
            let number = summary.number;
            let how = match &summary.state {
                ChangeState::Waiting if is_older(summary.prepared_at, self.limits.waits) => {
                    Ending::Expired
                }
                ChangeState::Made { at } | ChangeState::Mixed { at, .. } => {
                    kept_bytes += self.stored_bytes(number);
                    if !is_older(*at, self.limits.can_be_taken_back)
                        && kept_bytes <= self.limits.undo_bytes
                    {
                        continue;
                    }
                    Ending::TooOldToTakeBack
                }
                // The last number stays, so that no number is given twice.
                ChangeState::Ended { at, .. }
                    if is_older(*at, self.limits.can_be_taken_back) && Some(number) != last =>
                {
                    self.remove(number)?;
                    continue;
                }
                _ => continue,
            };
            let ended = self.end(number, how)?;
            if how == Ending::Expired {
                given_up.push(ended);
            }
        }
        Ok(given_up)
    }

    /// Ends the waiting changes that `is_dropped` names (CHG-30).
    pub fn drop_waiting(
        &self,
        is_dropped: impl Fn(&ChangeSummary) -> bool,
    ) -> Result<Vec<ChangeSummary>, StoreFailure> {
        self.end_waiting(Ending::Dropped, is_dropped)
    }

    fn end_waiting(
        &self,
        how: Ending,
        is_meant: impl Fn(&ChangeSummary) -> bool,
    ) -> Result<Vec<ChangeSummary>, StoreFailure> {
        let _making = self.hold_making();
        self.summaries()
            .into_iter()
            .filter(|summary| summary.state == ChangeState::Waiting && is_meant(summary))
            .map(|summary| self.end(summary.number, how))
            .collect()
    }

    /// Removes every trace of a person who is no longer on the site, so that
    /// nobody given the same name later finds it.
    pub fn forget_people(&self, is_gone: impl Fn(&str) -> bool) -> Result<(), StoreFailure> {
        let _making = self.hold_making();
        for summary in self.summaries() {
            let is_over = matches!(summary.state, ChangeState::Ended { .. });
            if !is_over && !summary.state.is_unfinished() && is_gone(&summary.person) {
                self.end(summary.number, Ending::Dropped)?;
            }
        }
        Ok(())
    }

    fn end(&self, number: u64, how: Ending) -> Result<ChangeSummary, StoreFailure> {
        let (mut record, _) = self.read(number)?;
        record.end(self.clock.now(), how);
        self.write(&mut self.entries(), &record)?;
        Ok(record.summary)
    }

    fn checked(
        &self,
        number: u64,
        digest: Sha256Digest,
        is_right: impl Fn(&ChangeState) -> bool,
    ) -> Result<ChangeRecord, DecisionError> {
        let record = self.record(number)?;
        if !is_right(&record.summary.state) {
            return Err(DecisionError::WrongState {
                number,
                state: record.summary.state,
            });
        }
        if record.summary.digest != digest {
            return Err(DecisionError::OtherDigest(number));
        }
        Ok(record)
    }

    fn stored_bytes(&self, number: u64) -> u64 {
        self.entries()
            .changes
            .get(&number)
            .map_or(0, |entry| entry.stored_bytes)
    }

    fn read(&self, number: u64) -> Result<(ChangeRecord, u64), StoreFailure> {
        let path = self.directory.join(file_name(number));
        let sealed = fs::read_to_string(&path).map_err(|source| match source.kind() {
            std::io::ErrorKind::InvalidData => StoreFailure::Damaged(number),
            _ => StoreFailure::Unreadable { path, source },
        })?;
        let record = sealing::open(&self.key, &sealed_with(number), &sealed)
            .and_then(|bytes| serde_json::from_slice::<ChangeRecord>(&bytes).ok())
            .filter(|record| {
                record.format_version == FORMAT_VERSION && record.is_consistent(number)
            })
            .ok_or(StoreFailure::Damaged(number))?;
        Ok((record, sealed.len() as u64))
    }

    fn write(&self, entries: &mut Entries, record: &ChangeRecord) -> Result<(), StoreFailure> {
        let number = record.summary.number;
        let bytes = serde_json::to_vec(record).map_err(StoreFailure::Serialize)?;
        let sealed = sealing::seal(&self.key, &sealed_with(number), &bytes)?;
        write_private_file(&self.directory, &file_name(number), sealed.as_bytes())?;
        entries.changes.insert(
            number,
            Entry {
                summary: record.summary.clone(),
                stored_bytes: sealed.len() as u64,
            },
        );
        Ok(())
    }

    fn remove(&self, number: u64) -> Result<(), StoreFailure> {
        let path = self.directory.join(file_name(number));
        fs::remove_file(&path).map_err(|source| StoreFailure::Unreadable { path, source })?;
        self.entries().changes.remove(&number);
        Ok(())
    }

    fn entries(&self) -> MutexGuard<'_, Entries> {
        // Each entry follows its file, so a thread that ended while it held the lock left the
        // table as the files are.
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn hold_making(&self) -> MutexGuard<'_, ()> {
        self.making.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn file_name(number: u64) -> String {
    format!("{number}{FILE_ENDING}")
}

fn sealed_with(number: u64) -> Vec<u8> {
    format!("anet change {number}").into_bytes()
}

fn stored_change(record: &ChangeRecord) -> Result<&SourceChange, StoreFailure> {
    record
        .change
        .as_ref()
        .ok_or(StoreFailure::Damaged(record.summary.number))
}

/// The change the way it is to go, and the mark its files carry meanwhile.
fn directed(change: &SourceChange, number: u64, direction: Direction) -> (SourceChange, String) {
    match direction {
        Direction::Make => (change.clone(), format!("change-{number}")),
        Direction::TakeBack => (change.reversed(), format!("undo-{number}")),
    }
}

fn finish(record: &mut ChangeRecord, at: DateTime<Utc>, direction: Direction) {
    match direction {
        Direction::Make => record.summary.state = ChangeState::Made { at },
        Direction::TakeBack => record.end(at, Ending::TakenBack),
    }
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
