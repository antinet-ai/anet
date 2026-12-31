//! What the screen asks of the service (specs/0199, TSC-5, TSC-15, TSC-21):
//! the routes every other command uses, over the person's own session, and
//! nothing read from the store or the site by the screen itself. The status
//! is asked once a second on a connection of its own, so that a long load
//! never stops the figures.

use super::pulls::{self, RunningPulls};
use super::state::{
    Activity, CatalogModel, Connection, Event, Fit, LoadedModel, Outcome, Request, Site, Status,
    StoredModel, Verb,
};
use crate::{CliError, Options, models, service_control};
use antinet::{AntinetError, Client, ConnectOptions, ModelQuestion};
use serde_json::Value;
use std::sync::Arc;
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

/// The models of the catalog built into this release (TSC-11).
pub fn catalog_models() -> Result<Vec<CatalogModel>, CliError> {
    let catalog = anet_catalog::Catalog::embedded()?;
    Ok(catalog
        .entries()
        .iter()
        .map(|entry| CatalogModel {
            name: format!("{}:{}", entry.name, entry.tag),
            store_name: entry.store_name(),
            bytes: entry.size + entry.parts.iter().map(|part| part.size).sum::<u64>(),
        })
        .collect())
}

fn status_of(answer: &Value) -> Status {
    let number = |value: &Value| value.as_u64().unwrap_or(0);
    Status {
        budget_bytes: number(&answer["budget_bytes"]),
        reserved_bytes: number(&answer["reserved_bytes"]),
        apps: answer["apps"]["address"]
            .as_str()
            .map(|address| (address.to_string(), answer["apps"]["open"] == true)),
        allow_pull: answer["allow_pull"] == true,
        store_free_bytes: answer["store_free_bytes"].as_u64(),
        loaded: answer["loaded"]
            .as_array()
            .map(|loaded| {
                loaded
                    .iter()
                    .map(|model| LoadedModel {
                        name: model["name"].as_str().unwrap_or_default().to_string(),
                        reserved_bytes: number(&model["reserved_bytes"]),
                        in_flight: number(&model["in_flight"]),
                        idle_seconds: number(&model["idle_seconds"]),
                        pinned: model["pinned"] == true,
                        answer_tokens: number(&model["answer_tokens"]),
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn stored_models(models: &[Value]) -> Vec<StoredModel> {
    models
        .iter()
        .map(|model| StoredModel {
            name: model["id"].as_str().unwrap_or_default().to_string(),
            kind: models::kind(model).to_string(),
            bytes: model["bytes"].as_u64().unwrap_or(0),
            needs_bytes: model["estimated_bytes"].as_u64(),
            loaded: model["loaded"] == true,
        })
        .collect()
}

fn connections_of(connections: &[Value]) -> Vec<Connection> {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    connections
        .iter()
        .map(|connection| Connection {
            name: text(&connection["name"]),
            kind: text(&connection["kind"]),
            place: match connection["command"].as_array() {
                Some(command) => command
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" "),
                None => text(&connection["path"]),
            },
            state: match connection["problem"].as_str() {
                Some(problem) => problem.to_string(),
                None if connection["may_change"] == true => "changes with a yes".to_string(),
                None => "read only".to_string(),
            },
        })
        .collect()
}

fn fit_of(answer: &Value) -> Fit {
    let reason = || {
        answer["model"]["reason"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    match answer["model"]["fits"].as_bool() {
        Some(true) => Fit::Fits,
        Some(false) => Fit::Refused(reason()),
        None => Fit::NotJudgedNow(reason()),
    }
}

/// Why the status could not be read: no site, no service, or its refusal.
fn site_of(error: &AntinetError, session: &Session) -> Site {
    match error {
        AntinetError::Connect { .. } => match service_control::no_site_here(session.options()) {
            Ok(true) => Site::None,
            Ok(false) => Site::ServiceStopped,
            Err(error) => Site::Failing(error.to_string()),
        },
        other => Site::Failing(other.to_string()),
    }
}

/// Asks for the status once a second until the screen is gone. A second
/// passes first, so that the first frame is drawn before any connection
/// (TSC-2) and each answer is one tick after the last.
async fn poll_status(session: Session, events: UnboundedSender<Event>) {
    let mut client: Option<Client> = None;
    let mut is_first = true;
    loop {
        if !is_first {
            tokio::time::sleep(STATUS_EVERY).await;
            if events.send(Event::Tick).is_err() {
                return;
            }
        }
        is_first = false;
        let mut connected = match client.take() {
            Some(connected) => connected,
            None => match session.connect().await {
                Ok(connected) => connected,
                Err(error) => {
                    if events
                        .send(Event::Status(Err(site_of(&error, &session))))
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
            },
        };
        let answered = match connected.status().await {
            Ok(answer) => {
                client = Some(connected);
                Ok(status_of(&answer))
            }
            Err(error) => Err(site_of(&error, &session)),
        };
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
        tokio::spawn(poll_status(session.clone(), events.clone()));
        tokio::spawn(take_requests(session, received, events, pulls.clone()));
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
    session: Session,
    mut requests: UnboundedReceiver<Request>,
    events: UnboundedSender<Event>,
    pulls: RunningPulls,
) {
    let mut client: Option<Client> = None;
    while let Some(request) = requests.recv().await {
        let event = match request {
            Request::Pull(model) => {
                tokio::spawn(pulls::run(model, events.clone(), pulls.clone()));
                continue;
            }
            Request::StopPull(model) => {
                pulls.stop(&model);
                continue;
            }
            Request::StartService => {
                let started = service_control::ensure_own_service(session.options()).await;
                Event::Ended(ended(
                    Verb::StartService,
                    "the service",
                    started.map(|()| String::new()),
                ))
            }
            // The loop itself leaves and opens the conversation.
            Request::Leave | Request::Chat(_) => continue,
            asked => {
                let mut connected = match client.take() {
                    Some(connected) => connected,
                    None => match session.connect().await {
                        Ok(connected) => connected,
                        Err(error) => {
                            if events.send(failure_of(&asked, error.into())).is_err() {
                                return;
                            }
                            continue;
                        }
                    },
                };
                let (event, keeps_connection) = ask(&mut connected, asked).await;
                if keeps_connection {
                    client = Some(connected);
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

/// One request over the connection, and whether the connection is still
/// good for the next: a refusal leaves it so, any other failure may not.
async fn ask(client: &mut Client, request: Request) -> (Event, bool) {
    let mut keeps_connection = true;
    let mut noted = |outcome: Result<Value, AntinetError>| -> Result<Value, CliError> {
        if let Err(error) = &outcome {
            keeps_connection = matches!(error, AntinetError::Refused { .. });
        }
        outcome.map_err(CliError::from)
    };
    let nothing = |_: Value| String::new();
    let event = match request {
        Request::ListModels => Event::Models(
            client
                .models()
                .await
                .map(|models| stored_models(&models))
                .map_err(|error| error.to_string()),
        ),
        Request::ListConnections => Event::Connections(
            client
                .connections()
                .await
                .map(|connections| connections_of(&connections))
                .map_err(|error| error.to_string()),
        ),
        Request::Fit(model) => {
            let question = ModelQuestion {
                name: model.clone(),
                ..ModelQuestion::default()
            };
            let fit = match noted(client.judge_model(&question).await) {
                Ok(answer) => fit_of(&answer),
                Err(error) => Fit::Unknown(error.to_string()),
            };
            Event::Fit { model, fit }
        }
        Request::Load(model) => {
            let loaded = noted(client.load_model(&model).await).map(nothing);
            Event::Ended(ended(Verb::Load, &model, loaded))
        }
        Request::Unload(model) => {
            let unloaded = noted(client.unload_model(&model).await).map(nothing);
            Event::Ended(ended(Verb::Unload, &model, unloaded))
        }
        Request::UnloadThenLoad { unload, load } => {
            match noted(client.unload_model(&unload).await) {
                Err(error) => Event::Ended(ended(Verb::Unload, &unload, Err(error))),
                Ok(_) => {
                    let loaded = noted(client.load_model(&load).await).map(nothing);
                    Event::Ended(ended(Verb::Load, &load, loaded))
                }
            }
        }
        Request::Remove(model) => {
            let removed = noted(client.remove_model(&model).await).map(nothing);
            Event::Ended(ended(Verb::Remove, &model, removed))
        }
        Request::Pull(_)
        | Request::StopPull(_)
        | Request::Chat(_)
        | Request::StartService
        | Request::Leave => unreachable!("taken before a connection is asked for"),
    };
    (event, keeps_connection)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_status_answer_is_read_with_each_models_own_figures() {
        let status = status_of(&serde_json::json!({
            "budget_bytes": 100, "reserved_bytes": 60, "allow_pull": true,
            "store_free_bytes": 5000,
            "apps": { "address": "http://127.0.0.1:11434", "open": true },
            "loaded": [{ "name": "a\u{1b}[2J", "reserved_bytes": 40, "in_flight": 1,
                         "idle_seconds": 0, "pinned": false, "answer_tokens": 7 }],
        }));
        assert_eq!(status.budget_bytes, 100);
        assert_eq!(
            status.apps,
            Some(("http://127.0.0.1:11434".to_string(), true))
        );
        assert_eq!(status.loaded[0].reserved_bytes, 40);
        assert_eq!(status.loaded[0].answer_tokens, 7);
        assert_eq!(
            fit_of(&serde_json::json!({ "model": { "fits": true } })),
            Fit::Fits
        );
        assert_eq!(
            fit_of(&serde_json::json!({ "model": { "fits": false, "reason": "too large" } })),
            Fit::Refused("too large".to_string())
        );
    }
}
