//! What the screen shows (specs/0199). It knows no terminal: a key or an
//! answer of the service goes in, the new state and the requests to send
//! come out (`update`), and the views draw what stands here.

mod offered;
#[cfg(test)]
mod offered_tests;
mod rows;
#[cfg(test)]
mod tests;
pub mod update;

pub use offered::OLDER_SERVICE;
pub use rows::{CatalogFit, RowState};
pub use update::update;

use std::time::Duration;

/// A key as the screen understands it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Character(char),
    Enter,
    Escape,
    Up,
    Down,
    PageUp,
    PageDown,
    Tab,
    Backspace,
    /// Ctrl-C.
    Interrupt,
}

/// What is known of the site (TSC-3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Site {
    /// Nothing was asked yet: the first frame (TSC-2).
    NotAskedYet,
    /// This account has no site.
    None,
    /// A site exists and its service does not answer.
    ServiceStopped,
    Answering,
    /// The service answers and refuses, or cannot be read: its reason.
    Failing(String),
    /// The person's sign-in was refused or the session has ended, with the
    /// service's reason. Nothing more is sent (TSC-41).
    SignedOut(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedModel {
    pub name: String,
    /// The bytes the budget holds for it (TSC-20).
    pub reserved_bytes: u64,
    pub in_flight: u64,
    pub idle_seconds: u64,
    pub pinned: bool,
    /// The answer tokens it has written since the service started (TSC-35).
    pub answer_tokens: u64,
}

/// One answer of `GET /v1/status`, as far as the screen shows it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Status {
    pub budget_bytes: u64,
    pub reserved_bytes: u64,
    /// The address for apps and whether it is open.
    pub apps: Option<(String, bool)>,
    pub allow_pull: bool,
    /// Those of `LoadModel`, `UnloadModel`, `ImportBundle` and
    /// `ManageConnections` that the site's policy allows the caller
    /// (TSC-36).
    pub caller_may: Vec<String>,
    /// How long the site lets a session of the caller's kind stay unused
    /// (TSC-45).
    pub session_idle_seconds: u64,
    /// The time between the answer before and this one, as the asker
    /// measured it; `None` for the first answer.
    pub milliseconds_since_the_answer_before: Option<u64>,
    pub store_free_bytes: Option<u64>,
    pub loaded: Vec<LoadedModel>,
}

/// A model of the store, from `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredModel {
    pub name: String,
    /// chat, embedding, reranker, decision or speech.
    pub kind: String,
    pub bytes: u64,
    /// What a load reserves; `None` while the service has not measured it.
    pub needs_bytes: Option<u64>,
    pub loaded: bool,
    /// Whether the site's policy allows the caller to chat with it
    /// (TSC-36).
    pub may_chat: bool,
}

impl StoredModel {
    pub fn chats(&self) -> bool {
        self.kind == "chat"
    }
}

/// A model of the catalog built into the release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogModel {
    /// The name it is pulled by, such as `qwen3:4b`.
    pub name: String,
    /// The name it is stored under once pulled.
    pub store_name: String,
    pub bytes: u64,
}

/// A connected folder, database or program (TSC-14).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connection {
    pub name: String,
    pub kind: String,
    pub place: String,
    pub state: String,
}

/// What the service said of loading a model (`POST /v1/models/fit`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fit {
    Asked,
    Fits,
    /// It does not fit, with the service's reason.
    Refused(String),
    /// The models in use leave no room to measure it now.
    NotJudgedNow(String),
    /// The question could not be asked.
    Unknown(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pull {
    pub name: String,
    /// `None` until the download has said how far it is.
    pub percent: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// The service refused it, or it failed: red, with its reason.
    Failed,
}

/// What an action of this screen does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verb {
    Load,
    Unload,
    Remove,
    Pull,
    StopPulling,
    StartService,
    SignOut,
    List,
}

impl Verb {
    /// As it stands before the model once done: `loaded qwen3:4b`.
    pub fn done(self) -> &'static str {
        match self {
            Self::Load => "loaded",
            Self::Unload => "unloaded",
            Self::Remove => "removed",
            Self::Pull => "pulled",
            Self::StopPulling => "stopped pulling",
            Self::StartService => "started",
            Self::SignOut => "signed out of",
            Self::List => "listed",
        }
    }

    /// As it stands after `could not`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Unload => "unload",
            Self::Remove => "remove",
            Self::Pull => "pull",
            Self::StopPulling => "stop pulling",
            Self::StartService => "start",
            Self::SignOut => "sign out of",
            Self::List => "list",
        }
    }
}

/// One line of the activity card: an action taken from this screen and how
/// it ended (TSC-7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Activity {
    pub verb: Verb,
    /// The model, or what else the action was on.
    pub model: String,
    pub outcome: Outcome,
    /// A size, or the service's reason with the command that fixes it
    /// (TSC-15).
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Models,
    Catalog,
    Connections,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    Table,
    Loaded,
    Activity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    Name,
    Size,
    LastUsed,
}

/// What the card at the top right is while it is the dialog (TSC-9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Card {
    /// The loaded models, or what the selected catalog model would take.
    Resting,
    /// A model of the store, with what a load of it would take.
    Model { name: String, fit: Option<Fit> },
    /// Removing a model: its name has to be typed (TSC-13).
    Remove { name: String, typed: String },
    /// Pulling a catalog model, before the yes (TSC-12).
    Pull { name: String },
    /// `q` while a pull runs (TSC-12).
    LeaveWhilePulling,
    /// Every key and its command (`?`).
    Keys,
}

/// What the loop is asked to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    ListModels,
    ListConnections,
    Fit(String),
    Load(String),
    Unload(String),
    /// Unloads the first and then loads the second.
    UnloadThenLoad {
        unload: String,
        load: String,
    },
    Remove(String),
    Pull(String),
    StopPull(String),
    Chat(String),
    StartService,
    /// Ends the session of a person who pressed no key for the site's idle
    /// limit (TSC-45).
    SignOut,
    Leave,
}

/// What happened outside the state.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Key(Key),
    Resized {
        columns: u16,
        rows: u16,
    },
    /// A second has passed.
    Tick,
    Status(Result<Status, Site>),
    Models(Result<Vec<StoredModel>, String>),
    Connections(Result<Vec<Connection>, String>),
    Fit {
        model: String,
        fit: Fit,
    },
    /// An action ended; the store is listed again after it.
    Ended(Activity),
    PullAdvanced {
        model: String,
        percent: u8,
    },
    PullEnded {
        model: String,
        activity: Activity,
    },
}

/// The smallest terminal the screen is drawn on (TSC-19).
pub const MIN_COLUMNS: u16 = 80;
pub const MIN_ROWS: u16 = 20;
/// The activity card shows the newest of these.
const ACTIVITIES_KEPT: usize = 20;
/// Figures older than this are marked with their age (TSC-5).
pub const LATE_AFTER: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// "Apple M4 · 32 GB", read by the CLI itself (TSC-2).
    pub machine: Option<String>,
    /// The person the screen was opened as with `--as` (TSC-40).
    pub signed_in_as: Option<String>,
    /// The memory a personal site made on this machine would be given,
    /// read by the CLI itself; the catalog is judged against it while no
    /// site exists (TSC-11).
    pub first_site_budget_bytes: Option<u64>,
    pub site: Site,
    pub status: Status,
    /// When the status was last answered, on the screen's own clock.
    pub status_at: Option<Duration>,
    /// The screen's clock: the time since it opened, moved by each tick.
    pub now: Duration,
    /// The seconds since the last key, counted by the ticks (TSC-45).
    pub seconds_without_a_key: u64,
    /// The tokens each loaded model wrote in the last second, by name.
    pub tokens_a_second: Vec<(String, u64)>,
    pub models: Vec<StoredModel>,
    pub catalog: Vec<CatalogModel>,
    pub connections: Vec<Connection>,
    pub view: View,
    pub focus: Focus,
    /// The selected row of each view's table, by the model's name, so that
    /// it stays on its model when the rows change.
    pub selected: usize,
    pub search: String,
    /// The search line takes what is typed.
    pub searching: bool,
    pub sort: Sort,
    /// The one kind shown; `None` shows every kind.
    pub kind_shown: Option<String>,
    pub card: Card,
    pub pulls: Vec<Pull>,
    pub activities: Vec<Activity>,
    /// The selected row of the activity card while it is in focus.
    pub activity_selected: usize,
    pub columns: u16,
    pub rows: u16,
}

impl State {
    pub fn new(
        machine: Option<String>,
        catalog: Vec<CatalogModel>,
        columns: u16,
        rows: u16,
    ) -> Self {
        Self {
            machine,
            signed_in_as: None,
            first_site_budget_bytes: None,
            site: Site::NotAskedYet,
            status: Status::default(),
            status_at: None,
            now: Duration::ZERO,
            seconds_without_a_key: 0,
            tokens_a_second: Vec::new(),
            models: Vec::new(),
            catalog,
            connections: Vec::new(),
            view: View::Models,
            focus: Focus::Table,
            selected: 0,
            search: String::new(),
            searching: false,
            sort: Sort::Name,
            kind_shown: None,
            card: Card::Resting,
            pulls: Vec::new(),
            activities: Vec::new(),
            activity_selected: 0,
            columns,
            rows,
        }
    }

    pub fn is_too_small(&self) -> bool {
        self.columns < MIN_COLUMNS || self.rows < MIN_ROWS
    }

    /// How old the figures are, once they are late (TSC-5).
    pub fn figures_age(&self) -> Option<Duration> {
        let age = self.now.saturating_sub(self.status_at?);
        (age > LATE_AFTER).then_some(age)
    }

    pub fn free_bytes(&self) -> u64 {
        self.status
            .budget_bytes
            .saturating_sub(self.status.reserved_bytes)
    }

    /// The memory a load is judged against and how much of it is free: the
    /// site's own while its service answers, and what a first site would
    /// be given where there is none. `None` where a site exists and
    /// nothing says what its memory is.
    pub fn memory_for_loads(&self) -> Option<(u64, u64)> {
        match self.site {
            Site::Answering => Some((self.status.budget_bytes, self.free_bytes())),
            Site::None => self.first_site_budget_bytes.map(|budget| (budget, budget)),
            Site::NotAskedYet | Site::ServiceStopped | Site::Failing(_) | Site::SignedOut(_) => {
                None
            }
        }
    }

    pub fn loaded(&self, name: &str) -> Option<&LoadedModel> {
        self.status.loaded.iter().find(|model| model.name == name)
    }

    pub fn stored(&self, name: &str) -> Option<&StoredModel> {
        self.models.iter().find(|model| model.name == name)
    }

    /// The loaded model whose unloading alone makes room for `needs_bytes`:
    /// one that is idle and not pinned, the smallest that is enough.
    pub fn unload_that_makes_room(&self, needs_bytes: u64, but_not: &str) -> Option<&LoadedModel> {
        let lacking = needs_bytes.checked_sub(self.free_bytes())?;
        self.status
            .loaded
            .iter()
            .filter(|model| {
                model.name != but_not
                    && model.in_flight == 0
                    && !model.pinned
                    && model.reserved_bytes >= lacking
            })
            .min_by_key(|model| model.reserved_bytes)
    }

    fn note(&mut self, activity: Activity) {
        self.activities.insert(0, activity);
        self.activities.truncate(ACTIVITIES_KEPT);
    }
}
