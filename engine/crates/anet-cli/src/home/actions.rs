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
    password: Option<Arc<Zeroizing<String>>>,
}

impl Session {
    pub fn new(options: Options, password: Option<Zeroizing<String>>) -> Self {
        Self {
            options: Arc::new(options),
            password: password.map(Arc::new),
        }
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The password the person gave, for the chat the screen opens.
    pub fn password(&self) -> Option<Arc<Zeroizing<String>>> {
        self.password.clone()
    }

    fn is_a_person(&self) -> bool {
        self.options.person.is_some() && self.password.is_some()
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
        if let (Some(person), Some(password)) = (&self.options.person, &self.password) {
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
            self.signed_out.store(true, Ordering::Relaxed);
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

/// Asks for the status once a second until the screen is gone or the
/// person is signed out. A second passes first, so that the first frame is
/// drawn before any connection (TSC-2) and each answer is one tick after
/// the last.
async fn poll_status(link: Arc<Link>, events: UnboundedSender<Event>) {
    let mut is_first = true;
    loop {
        if !is_first {
            tokio::time::sleep(STATUS_EVERY).await;
            if events.send(Event::Tick).is_err() {
                return;
            }
        }
        is_first = false;
        if link.is_signed_out() {
            return;
        }
        let mut slot = link.client.lock().await;
        let mut connected = match slot.take() {
            Some(connected) => connected,
            None => match link.session.connect().await {
                Ok(connected) => connected,
                Err(error) => {
                    drop(slot);
                    let site = link.site_after(&error, true);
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
        tokio::spawn(poll_status(for_the_status, events.clone()));
        tokio::spawn(take_requests(
            for_the_actions,
            received,
            events,
            pulls.clone(),
        ));
        Self { requests, pulls }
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
            _ if link.is_signed_out() => continue,
            asked => {
                let mut slot = link.client.lock().await;
                let mut connected = match slot.take() {
                    Some(connected) => connected,
                    None => match link.session.connect().await {
                        Ok(connected) => connected,
                        Err(error) => {
                            drop(slot);
                            let event = if link.signs_out(&error, true) {
                                Event::Status(Err(link.site_after(&error, true)))
                            } else {
                                failure_of(&asked, error.into())
                            };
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
                        drop(slot);
                        let site = link.site_after(&error, false);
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
        | Request::Leave => unreachable!("taken before a connection is asked for"),
    };
    (event, after)
}
