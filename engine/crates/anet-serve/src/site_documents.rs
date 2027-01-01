//! The documents of each connected folder, read ahead of any question (specs/0200, FIL-11,
//! FIL-12 and FIL-16).
//!
//! Taking the text out of a document is too slow to happen inside a question. So the service
//! reads a connection's documents when the folder is connected, when the service starts and
//! after a call has looked at the folder, one document at a time on one thread for the whole
//! site. The text stays in the service's memory, for each connection apart, and is gone when
//! the connection is removed and when the service stops.

use crate::errors::ServeError;
use anet_connections::{
    CallError, DocumentTexts, DocumentsState, Folder, HelperProgram, StopSignal, TextRoom,
};
use anet_host::EngineBudget;
use anet_trust::AccessControl;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The memory the text of all the site's documents may fill, which is taken
/// from the engine's budget as it is filled.
const ROOM_FOR_TEXT_BYTES: usize = 256 * 1024 * 1024;
/// How long one look at a folder's documents may take before the next call
/// starts another.
const TIME_FOR_A_LOOK: Duration = Duration::from_secs(60 * 60);

pub(crate) struct SiteDocuments {
    access: Arc<AccessControl>,
    reader: HelperProgram,
    room: Arc<TextRoom>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    kept: BTreeMap<String, Kept>,
    /// The connections whose documents wait for a look, in the order asked.
    waiting: VecDeque<String>,
    is_reading: bool,
}

struct Kept {
    folder: PathBuf,
    texts: Arc<DocumentTexts>,
    /// How far the documents are read, as the last look at them found it.
    seen: Option<DocumentsState>,
    /// Ends the look at this folder that runs now.
    stop: Option<StopSignal>,
}

impl Drop for Kept {
    /// A connection that is removed or reads another folder is looked at no
    /// further.
    fn drop(&mut self) {
        if let Some(stop) = &self.stop {
            stop.stop();
        }
    }
}

impl SiteDocuments {
    pub(crate) fn new(
        access: Arc<AccessControl>,
        reader: HelperProgram,
        budget: Arc<EngineBudget>,
    ) -> Arc<Self> {
        Arc::new(Self {
            access,
            reader,
            room: TextRoom::within(ROOM_FOR_TEXT_BYTES, budget),
            state: Mutex::default(),
        })
    }

    /// The place for the text of the documents of `connection`, which reads
    /// `folder`. A connection that now reads another folder starts empty.
    pub(crate) fn texts_of(&self, connection: &str, folder: &Path) -> Arc<DocumentTexts> {
        let mut state = self.lock();
        if let Some(kept) = state.kept.get(connection)
            && kept.folder == folder
        {
            return Arc::clone(&kept.texts);
        }
        let texts = DocumentTexts::new(self.reader.clone(), Arc::clone(&self.room));
        state.kept.insert(
            connection.to_string(),
            Kept {
                folder: folder.to_path_buf(),
                texts: Arc::clone(&texts),
                seen: None,
                stop: None,
            },
        );
        texts
    }

    /// Lets go of the text of every connection that is not among
    /// `connections` with the folder it reads.
    pub(crate) fn keep_only(&self, connections: &BTreeMap<String, PathBuf>) {
        self.lock()
            .kept
            .retain(|name, kept| connections.get(name) == Some(&kept.folder));
    }

    /// How far the documents of `connection` were read at the last look, or
    /// `None` before the first look is over.
    pub(crate) fn seen(&self, connection: &str, folder: &Path) -> Option<DocumentsState> {
        self.lock()
            .kept
            .get(connection)
            .filter(|kept| kept.folder == folder)
            .and_then(|kept| kept.seen.clone())
    }

    /// Reads what is not read yet of the documents of these connections, on
    /// a thread of its own, after those that wait already.
    pub(crate) fn read_ahead(
        self: &Arc<Self>,
        connections: impl IntoIterator<Item = (String, PathBuf)>,
    ) -> Result<(), ServeError> {
        for (connection, folder) in connections {
            self.texts_of(&connection, &folder);
            let mut state = self.lock();
            if !state.waiting.contains(&connection) {
                state.waiting.push_back(connection);
            }
        }
        let mut state = self.lock();
        if state.is_reading || state.waiting.is_empty() {
            return Ok(());
        }
        state.is_reading = true;
        drop(state);
        let documents = Arc::clone(self);
        let started = std::thread::Builder::new()
            .name("documents-ahead".to_string())
            .spawn(move || documents.read_what_waits());
        if let Err(error) = started {
            self.lock().is_reading = false;
            return Err(ServeError::Engine(format!(
                "the thread that reads connected documents did not start: {error}"
            )));
        }
        Ok(())
    }

    fn read_what_waits(&self) {
        loop {
            let next = {
                let mut state = self.lock();
                let Some(connection) = state.waiting.pop_front() else {
                    state.is_reading = false;
                    return;
                };
                let stop = StopSignal::after(TIME_FOR_A_LOOK);
                state.kept.get_mut(&connection).map(|kept| {
                    kept.stop = Some(stop.clone());
                    let (folder, texts) = (kept.folder.clone(), Arc::clone(&kept.texts));
                    (connection, folder, texts, stop)
                })
            };
            // A connection removed while it waited has nothing to read.
            let Some((connection, folder, texts, stop)) = next else {
                continue;
            };
            let looked = Folder::new(folder.clone())
                .reading_documents_with(Arc::clone(&texts))
                .read_documents_ahead(&stop, |seen| {
                    if let Some(kept) = self.lock().kept.get_mut(&connection)
                        && Arc::ptr_eq(&kept.texts, &texts)
                    {
                        kept.seen = Some(seen.clone());
                    }
                });
            match looked {
                // The connection was removed, or reads another folder now.
                Ok(()) | Err(CallError::Stopped) => {}
                // The folder is not named: the log holds no file name (specs/0170, CNX-13).
                Err(error) => {
                    tracing::warn!(%error, "the documents of a connected folder could not be read");
                }
            }
            self.record_left_out(&connection, &texts);
        }
    }

    /// Writes to the security log how many documents of `connection` were
    /// left unread since this was last done, by kind and reason (FIL-16).
    pub(crate) fn record_left_out(&self, connection: &str, texts: &DocumentTexts) {
        for ((kind, reason), count) in texts.take_refused() {
            let recorded = self.access.record_documents_left_out(
                connection,
                kind.as_str(),
                reason.as_str(),
                count,
            );
            if let Err(error) = recorded {
                tracing::error!(%error, "documents left unread could not be written to the log");
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // Every change is one insert, one removal or one flag, so a thread that ended while
        // it held the lock left the state whole.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
