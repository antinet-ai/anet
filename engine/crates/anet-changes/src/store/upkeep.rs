//! What the store lets go of: changes nobody decided on, undo that was kept long enough, and
//! people who left (specs/0177, CHG-20, CHG-26, CHG-30).

use super::{ChangeStore, file_name};
use crate::failures::StoreFailure;
use crate::record::{ChangeState, ChangeSummary, Ending};
use chrono::{DateTime, TimeDelta, Utc};
use std::fs;
use std::io::ErrorKind;

impl ChangeStore {
    /// Lets go of what has been kept long enough, and answers the changes
    /// that waited in vain (CHG-20, CHG-26).
    pub fn give_up_old(&self) -> Result<Vec<ChangeSummary>, StoreFailure> {
        let _making = self.hold_making();
        let now = self.clock.now();
        let is_older = |at: DateTime<Utc>, than: TimeDelta| now.signed_duration_since(at) >= than;
        let last = self.entries().changes.keys().max().copied();
        let mut newest_first = self.summaries();
        newest_first.sort_by_key(|summary| std::cmp::Reverse(last_changed(summary)));
        let mut kept_bytes = 0;
        let mut given_up = Vec::new();
        for summary in newest_first {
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
            given_up.extend(ended.filter(|_| how == Ending::Expired));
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

    pub(super) fn end_waiting(
        &self,
        how: Ending,
        is_meant: impl Fn(&ChangeSummary) -> bool,
    ) -> Result<Vec<ChangeSummary>, StoreFailure> {
        let _making = self.hold_making();
        self.summaries()
            .into_iter()
            .filter(|summary| summary.state == ChangeState::Waiting && is_meant(summary))
            .filter_map(|summary| self.end(summary.number, how).transpose())
            .collect()
    }

    /// Removes every trace of a person who is no longer on the site, so that
    /// nobody given the same name later finds it.
    pub fn forget_people(&self, is_gone: impl Fn(&str) -> bool) -> Result<(), StoreFailure> {
        let _making = self.hold_making();
        for summary in self.summaries() {
            if summary.state.is_unfinished() || !is_gone(&summary.person) {
                continue;
            }
            let Some(mut record) = self.read_or_set_aside(summary.number) else {
                continue;
            };
            if !matches!(summary.state, ChangeState::Ended { .. }) {
                record.end(self.clock.now(), Ending::Dropped);
            }
            record.summary.person.clear();
            self.write(&mut self.entries(), &record)?;
        }
        Ok(())
    }

    /// `None` where the change does not open any more.
    fn end(&self, number: u64, how: Ending) -> Result<Option<ChangeSummary>, StoreFailure> {
        let Some(mut record) = self.read_or_set_aside(number) else {
            return Ok(None);
        };
        record.end(self.clock.now(), how);
        self.write(&mut self.entries(), &record)?;
        Ok(Some(record.summary))
    }

    fn stored_bytes(&self, number: u64) -> u64 {
        self.entries()
            .changes
            .get(&number)
            .map_or(0, |entry| entry.stored_bytes)
    }

    fn remove(&self, number: u64) -> Result<(), StoreFailure> {
        let path = self.directory.join(file_name(number));
        match fs::remove_file(&path) {
            Err(source) if source.kind() != ErrorKind::NotFound => {
                return Err(StoreFailure::Unreadable { path, source });
            }
            _ => {}
        }
        self.entries().changes.remove(&number);
        Ok(())
    }
}

fn last_changed(summary: &ChangeSummary) -> DateTime<Utc> {
    match &summary.state {
        ChangeState::Made { at } | ChangeState::Mixed { at, .. } => *at,
        _ => summary.prepared_at,
    }
}
