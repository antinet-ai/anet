//! What each connected folder holds, as its tools tell a model (specs/0201, WIC-3).
//!
//! A description is made when a folder is connected and when the service starts, and it stays
//! the same from request to request, so that the prompts of a conversation start alike and the
//! engine reads that start once (specs/0170, CNX-4). A request reads no folder to build its
//! prompt, but for a folder that was not looked at yet.

use crate::errors::ServeError;
use anet_connections::{Folder, FolderDescription, StopSignal};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long a look at a connection's contents may take.
pub(crate) const TIME_TO_LOOK: Duration = Duration::from_secs(15);
/// The age from which a description is made again for the requests that
/// follow.
const MOST_AGE: Duration = Duration::from_secs(24 * 60 * 60);

pub(crate) struct FolderDescriptions {
    kept: Mutex<BTreeMap<PathBuf, Kept>>,
    most_age: Duration,
}

struct Kept {
    /// `None` where the folder could not be looked at.
    description: Option<FolderDescription>,
    made_at: Instant,
    is_being_made_again: bool,
}

impl Kept {
    fn new(description: Option<FolderDescription>) -> Self {
        Self {
            description,
            made_at: Instant::now(),
            is_being_made_again: false,
        }
    }
}

impl FolderDescriptions {
    pub(crate) fn new() -> Arc<Self> {
        Self::made_again_after(MOST_AGE)
    }

    fn made_again_after(most_age: Duration) -> Arc<Self> {
        Arc::new(Self {
            kept: Mutex::default(),
            most_age,
        })
    }

    /// Keeps what a look at `folder` has just given.
    pub(crate) fn keep(&self, folder: &Path, description: Option<FolderDescription>) {
        self.lock()
            .insert(folder.to_path_buf(), Kept::new(description));
    }

    /// Lets go of every description but those of `folders`.
    pub(crate) fn keep_only(&self, folders: &BTreeSet<PathBuf>) {
        self.lock().retain(|folder, _| folders.contains(folder));
    }

    /// What is kept for `folder`, without a look at it.
    pub(crate) fn kept(&self, folder: &Path) -> Option<FolderDescription> {
        self.lock()
            .get(folder)
            .and_then(|kept| kept.description.clone())
    }

    /// Makes sure a request finds a description of `folder`: looks at the
    /// folder where none is kept, and where the kept one is old, starts a
    /// look whose result the requests that follow get.
    pub(crate) fn be_ready_for_a_request(
        self: &Arc<Self>,
        folder: &Path,
    ) -> Result<(), ServeError> {
        let is_old = {
            let mut kept = self.lock();
            match kept.get_mut(folder) {
                None => None,
                Some(kept) if kept.is_being_made_again => Some(false),
                Some(kept) => {
                    let is_old = kept.made_at.elapsed() >= self.most_age;
                    kept.is_being_made_again = is_old;
                    Some(is_old)
                }
            }
        };
        match is_old {
            Some(false) => Ok(()),
            Some(true) => self.look_in_background(vec![folder.to_path_buf()]),
            None => {
                let description = look_at(folder);
                self.lock()
                    .entry(folder.to_path_buf())
                    .or_insert_with(|| Kept::new(description));
                Ok(())
            }
        }
    }

    /// Looks at each of `folders` on a thread of its own and keeps what it
    /// finds.
    pub(crate) fn look_in_background(
        self: &Arc<Self>,
        folders: Vec<PathBuf>,
    ) -> Result<(), ServeError> {
        if folders.is_empty() {
            return Ok(());
        }
        let descriptions = Arc::clone(self);
        std::thread::Builder::new()
            .name("folder-descriptions".to_string())
            .spawn(move || {
                for folder in folders {
                    let description = look_at(&folder);
                    descriptions.keep(&folder, description);
                }
            })
            .map(|_| ())
            .map_err(|error| {
                ServeError::Engine(format!(
                    "the thread that looks at connected folders did not start: {error}"
                ))
            })
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<PathBuf, Kept>> {
        // Every change is one insert or one removal, so a thread that ended while it held the
        // lock left the map whole.
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What `folder` holds, or `None` where it cannot be listed: its tools then
/// say nothing of its contents, and the connection's state names the problem.
fn look_at(folder: &Path) -> Option<FolderDescription> {
    let looked =
        Folder::new(folder.to_path_buf()).described_contents(&StopSignal::after(TIME_TO_LOOK));
    match looked {
        Ok((_, description)) => description,
        Err(error) => {
            // The folder is not named: the log holds no file name (specs/0170, CNX-13).
            tracing::warn!(%error, "a connected folder could not be looked at");
            None
        }
    }
}

#[cfg(test)]
#[path = "folder_descriptions_tests.rs"]
mod tests;
