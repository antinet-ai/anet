//! What the screen asks of the service (specs/0199, TSC-5, TSC-15, TSC-21):
//! the routes every other command uses, over the person's own session, and
//! nothing read from the store or the site by the screen itself. The status
//! is asked once a second on a connection of its own, so that a long load
//! never stops the figures; a person signed in with `--as` has one
//! connection for both, since each connection is a session of its own and
//! a person holds two at most (TSC-40).

use super::answers::{connections_of, fit_of, status_of, stored_models};
use super::pulls::{self, RunningPulls};
use super::state::{Activity, Event, Fit, OLDER_SERVICE, Outcome, Request, Site, Verb};
use crate::{CliError, Options, service_control};
use antinet::{AntinetError, Client, ConnectOptions, ModelQuestion};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use zeroize::Zeroizing;

/// The status is asked for once a second (TSC-5).
const STATUS_EVERY: Duration = Duration::from_secs(1);

/// Who the screen acts as: the account's own session, or a person of an
/// enterprise site who gave the password once (TSC-16).
#[derive(Clone)]
pub struct Session {
    options: Arc<Options>,
    /// Held in memory until the person is signed out, then dropped, which
    /// overwrites it.
    password: Arc<std::sync::Mutex<Option<Arc<Zeroizing<String>>>>>,
}

impl Session {
    pub fn new(options: Options, password: Option<Zeroizing<String>>) -> Self {
        Self {
            options: Arc::new(options),
            password: Arc::new(std::sync::Mutex::new(password.map(Arc::new))),
        }
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The password the person gave, for the chat the screen opens; `None`
    /// once the person is signed out.
    pub fn password(&self) -> Option<Arc<Zeroizing<String>>> {
        self.password
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn forget_the_password(&self) {
        self.password
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
    }

    fn is_a_person(&self) -> bool {
        self.options.person.is_some()
    }

    async fn connect(&self) -> Result<Client, AntinetError> {
        let socket = self
            .options
            .socket()
            .map_err(|error| AntinetError::Answer(error.to_string()))?;
        let mut client = Client::connect(&ConnectOptions {
            socket: Some(socket),
            ..ConnectOptions::default()
        })
        .await?;
        if let Some(person) = &self.options.person {
            let password = self.password().ok_or_else(|| {
                AntinetError::Request(format!("{person} is signed out of this screen"))
            })?;
            client.login(person, password.as_str()).await?;
        }
        Ok(client)
    }
}

/// One connection to the service, opened when it is first needed and
/// again after it broke. Whoever holds the lock has the connection to
/// itself for one request.
struct Link {
    session: Session,
    client: tokio::sync::Mutex<Option<Client>>,
    /// Set once a person's sign-in was refused or the session has ended:
    /// from then on nothing is sent and no sign-in is tried again, since a
    /// second try can lock the account and would undo an administrator's
    /// ending of the session (TSC-41).
    signed_out: Arc<AtomicBool>,
}

impl Link {
    fn new(session: Session, signed_out: Arc<AtomicBool>) -> Self {
        Self {
            session,
            client: tokio::sync::Mutex::new(None),
            signed_out,
        }
    }

    fn is_signed_out(&self) -> bool {
        self.signed_out.load(Ordering::Relaxed)
    }

    /// From here on nothing is sent and the password is gone.
    fn sign_out(&self) {
        self.signed_out.store(true, Ordering::Relaxed);
        self.session.forget_the_password();
    }

    /// Whether `error` ends a person's session for good: a refused sign-in,
    /// or the answer that the session is no more.
    fn signs_out(&self, error: &AntinetError, while_signing_in: bool) -> bool {
        self.session.is_a_person()
            && matches!(error, AntinetError::Refused { .. })
            && (while_signing_in || error.status() == Some(401))
    }

    /// Why the service could not be asked: no site, no service, a person
    /// who is signed out, or its refusal.
    fn site_after(&self, error: &AntinetError, while_signing_in: bool) -> Site {
        if self.signs_out(error, while_signing_in) {
            self.sign_out();
            return Site::SignedOut(match error {
                AntinetError::Refused { message, .. } => message.clone(),
                other => other.to_string(),
            });
        }
        match error {
            AntinetError::Connect { .. } => {
                match service_control::no_site_here(self.session.options()) {
                    Ok(true) => Site::None,
                    Ok(false) => Site::ServiceStopped,
                    Err(error) => Site::Failing(error.to_string()),
                }
            }
            other => Site::Failing(other.to_string()),
        }
    }
}

/// The screen's clock: a tick every second, whatever the service is doing,
/// so that figures that are late are marked as late while a long action
/// holds a signed-in person's one connection. While a conversation has the
/// terminal the clock stands still, since its keys are not the screen's.
async fn tick(events: UnboundedSender<Event>, is_paused: Arc<AtomicBool>) {
    loop {
        tokio::time::sleep(STATUS_EVERY).await;
        if !is_paused.load(Ordering::Relaxed) && events.send(Event::Tick).is_err() {
            return;
        }
    }
}

/// Asks for the status once a second until the screen is gone or the
/// person is signed out. The first question is asked at once, after the
/// first frame was drawn (TSC-2).
async fn poll_status(link: Arc<Link>, events: UnboundedSender<Event>) {
    let mut is_first = true;
    loop {
        if !is_first {
            tokio::time::sleep(STATUS_EVERY).await;
        }
        is_first = false;
        let mut slot = link.client.lock().await;
        // Looked at under the lock: the other task may have been refused
        // while this one waited, and a refusal is final (TSC-41).
        if link.is_signed_out() {
            return;
        }
        let mut connected = match slot.take() {
            Some(connected) => connected,
            None => match link.session.connect().await {
                Ok(connected) => connected,
                Err(error) => {
                    let site = link.site_after(&error, true);
                    drop(slot);
                    if events.send(Event::Status(Err(site))).is_err() {
                        return;
                    }
                    continue;
                }
            },
        };
        let answered = match connected.status().await {
            Ok(answer) => {
                *slot = Some(connected);
                status_of(&answer).ok_or_else(|| Site::Failing(OLDER_SERVICE.to_string()))
            }
            Err(error) => {
                // A refusal leaves the connection good for the next second.
                if matches!(error, AntinetError::Refused { .. }) {
                    *slot = Some(connected);
                }
                Err(link.site_after(&error, false))
            }
        };
        drop(slot);
        if events.send(Event::Status(answered)).is_err() {
            return;
        }
    }
}

/// The requests the screen sends, taken one after the other.
pub struct Actions {
    requests: UnboundedSender<Request>,
    pulls: RunningPulls,
    clock_is_paused: Arc<AtomicBool>,
}

impl Actions {
    pub fn start(session: Session, events: UnboundedSender<Event>) -> Self {
        let (requests, received) = unbounded_channel();
        let pulls = RunningPulls::default();
        let signed_out = Arc::new(AtomicBool::new(false));
        let for_the_status = Arc::new(Link::new(session.clone(), Arc::clone(&signed_out)));
        let for_the_actions = if session.is_a_person() {
            Arc::clone(&for_the_status)
        } else {
            Arc::new(Link::new(session, signed_out))
        };
        let clock_is_paused = Arc::new(AtomicBool::new(false));
        tokio::spawn(tick(events.clone(), Arc::clone(&clock_is_paused)));
        tokio::spawn(poll_status(for_the_status, events.clone()));
        tokio::spawn(take_requests(
            for_the_actions,
            received,
            events,
            pulls.clone(),
        ));
        Self {
            requests,
            pulls,
            clock_is_paused,
        }
    }

    /// Stops and starts the screen's clock around a conversation.
    pub fn pause_the_clock(&self, paused: bool) {
        self.clock_is_paused.store(paused, Ordering::Relaxed);
    }

    pub fn send(&self, request: Request) {
        // The task ends only with the screen, which sends nothing after.
        let _ = self.requests.send(request);
    }

    /// Stops every pull that still runs, as Ctrl-C in `anet pull` does, so
    /// that nothing is left running behind the screen (TSC-12).
    pub fn stop_every_pull(&self) {
        self.pulls.stop_all();
    }
}

async fn take_requests(
    link: Arc<Link>,
    mut requests: UnboundedReceiver<Request>,
    events: UnboundedSender<Event>,
    pulls: RunningPulls,
) {
    while let Some(request) = requests.recv().await {
        let event = match request {
            Request::Pull(model) => {
                let socket = link.session.options().socket.clone();
                tokio::spawn(pulls::run(model, socket, events.clone(), pulls.clone()));
                continue;
            }
            Request::StopPull(model) => {
                pulls.stop(&model);
                continue;
            }
            Request::StartService => {
                let started = service_control::ensure_own_service(link.session.options()).await;
                Event::Ended(ended(
                    Verb::StartService,
                    "the service",
                    started.map(|()| String::new()),
                ))
            }
            // The loop itself leaves and opens the conversation.
            Request::Leave | Request::Chat(_) => continue,
            Request::SignOut => {
                // Nothing is sent after this, whoever holds the connection
                // now; the session is ended on it, and closing it ends the
                // session as well where the logout could not be sent.
                link.sign_out();
                let connected = link.client.lock().await.take();
                match connected {
                    Some(mut connected) => match connected.logout().await {
                        Ok(()) => continue,
                        Err(error) => {
                            Event::Ended(ended(Verb::SignOut, "the session", Err(error.into())))
                        }
                    },
                    None => continue,
                }
            }
            asked => {
                let mut slot = link.client.lock().await;
                if link.is_signed_out() {
                    continue;
                }
                let mut connected = match slot.take() {
                    Some(connected) => connected,
                    None => match link.session.connect().await {
                        Ok(connected) => connected,
                        Err(error) => {
                            let event = if link.signs_out(&error, true) {
                                Event::Status(Err(link.site_after(&error, true)))
                            } else {
                                failure_of(&asked, error.into())
                            };
                            drop(slot);
                            if events.send(event).is_err() {
                                return;
                            }
                            continue;
                        }
                    },
                };
                let (event, after) = ask(&mut connected, asked).await;
                match after {
                    After::Keep => *slot = Some(connected),
                    After::Drop => {}
                    After::Unauthenticated(error) if link.signs_out(&error, false) => {
                        let site = link.site_after(&error, false);
                        drop(slot);
                        if events.send(event).is_err()
                            || events.send(Event::Status(Err(site))).is_err()
                        {
                            return;
                        }
                        continue;
                    }
                    After::Unauthenticated(_) => *slot = Some(connected),
                }
                event
            }
        };
        if events.send(event).is_err() {
            return;
        }
    }
}

pub(super) fn ended(verb: Verb, model: &str, outcome: Result<String, CliError>) -> Activity {
    match outcome {
        Ok(detail) => Activity {
            verb,
            model: model.to_string(),
            outcome: Outcome::Done,
            detail,
        },
        Err(error) => Activity {
            verb,
            model: model.to_string(),
            outcome: Outcome::Failed,
            detail: error.to_string(),
        },
    }
}

/// What a request that could not even be sent is shown as.
fn failure_of(request: &Request, error: CliError) -> Event {
    let failed = |verb, model: &str| Event::Ended(ended(verb, model, Err(error)));
    match request {
        Request::ListModels => Event::Models(Err(String::new())),
        Request::ListConnections => Event::Connections(Err(String::new())),
        Request::Fit(model) => Event::Fit {
            model: model.clone(),
            fit: Fit::Unknown("the service does not answer".to_string()),
        },
        Request::Load(model) | Request::UnloadThenLoad { load: model, .. } => {
            failed(Verb::Load, model)
        }
        Request::Unload(model) => failed(Verb::Unload, model),
        Request::Remove(model) => failed(Verb::Remove, model),
        Request::Pull(model) => failed(Verb::Pull, model),
        Request::StopPull(model) => failed(Verb::StopPulling, model),
        Request::Chat(model) => failed(Verb::Load, model),
        Request::StartService | Request::Leave => failed(Verb::StartService, "the service"),
        Request::SignOut => failed(Verb::SignOut, "the session"),
    }
}

/// What becomes of the connection after a request.
enum After {
    /// A refusal leaves it good for the next request.
    Keep,
    /// Any other failure may have broken it.
    Drop,
    /// The service does not know the caller's session (any more).
    Unauthenticated(AntinetError),
}

impl After {
    fn of(error: &AntinetError) -> Self {
        match error {
            AntinetError::Refused {
                status: 401,
                code,
                message,
            } => Self::Unauthenticated(AntinetError::Refused {
                status: 401,
                code: code.clone(),
                message: message.clone(),
            }),
            AntinetError::Refused { .. } => Self::Keep,
            _ => Self::Drop,
        }
    }
}

/// One request over the connection, and what becomes of the connection.
async fn ask(client: &mut Client, request: Request) -> (Event, After) {
    let mut after = After::Keep;
    let mut noted = |error: AntinetError| -> CliError {
        after = After::of(&error);
        CliError::from(error)
    };
    let nothing = |_: Value| String::new();
    let event = match request {
        Request::ListModels => Event::Models(match client.models().await {
            Ok(models) => stored_models(&models).ok_or_else(|| OLDER_SERVICE.to_string()),
            Err(error) => Err(noted(error).to_string()),
        }),
        Request::ListConnections => Event::Connections(
            client
                .connections()
                .await
                .map(|connections| connections_of(&connections))
                .map_err(|error| noted(error).to_string()),
        ),
        Request::Fit(model) => {
            let question = ModelQuestion {
                name: model.clone(),
                ..ModelQuestion::default()
            };
            let fit = match client.judge_model(&question).await {
                Ok(answer) => fit_of(&answer),
                Err(error) => Fit::Unknown(noted(error).to_string()),
            };
            Event::Fit { model, fit }
        }
        Request::Load(model) => {
            let loaded = client.load_model(&model).await.map(nothing);
            Event::Ended(ended(Verb::Load, &model, loaded.map_err(&mut noted)))
        }
        Request::Unload(model) => {
            let unloaded = client.unload_model(&model).await.map(nothing);
            Event::Ended(ended(Verb::Unload, &model, unloaded.map_err(&mut noted)))
        }
        Request::UnloadThenLoad { unload, load } => match client.unload_model(&unload).await {
            Err(error) => Event::Ended(ended(Verb::Unload, &unload, Err(noted(error)))),
            Ok(_) => {
                let loaded = client.load_model(&load).await.map(nothing);
                Event::Ended(ended(Verb::Load, &load, loaded.map_err(&mut noted)))
            }
        },
        Request::Remove(model) => {
            let removed = client.remove_model(&model).await.map(nothing);
            Event::Ended(ended(Verb::Remove, &model, removed.map_err(&mut noted)))
        }
        Request::Pull(_)
        | Request::StopPull(_)
        | Request::Chat(_)
        | Request::StartService
        | Request::SignOut
        | Request::Leave => unreachable!("taken before a connection is asked for"),
    };
    (event, after)
}
