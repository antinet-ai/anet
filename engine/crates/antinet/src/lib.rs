//! The Rust SDK of the local anet service (specs/0059).
//!
//! ```no_run
//! # async fn run() -> Result<(), antinet::AntinetError> {
//! use antinet::{ChatRequest, Client, ConnectOptions, Message};
//! let mut client = Client::connect(&ConnectOptions::default()).await?;
//! let reply = client.chat(&ChatRequest::new("qwen3", vec![Message::user("Hello")])).await?;
//! # Ok(()) }
//! ```
//!
//! Without `login`, the service knows the caller by its operating-system
//! account, which the site binds to a program. After it, every request
//! through the client is the person's. A client holds one connection and its
//! methods take `&mut self`, so requests on one client take turns; open more
//! clients for parallel calls.

mod chat;
mod connection;
mod decisions;
mod errors;
mod evidence;
mod import;
#[cfg(all(test, unix))]
mod lifecycle_tests;
pub mod personal_pipe;
mod rerank;
#[cfg(all(test, unix))]
mod scripted_service;
mod site_home;
mod typed;

pub use chat::{
    ChatChunk, ChatCompletion, ChatRequest, ChatStream, Choice, ChunkChoice,
    CompletionTokensDetails, Delta, FunctionCall, IndexedToolCall, Message, PromptTokensDetails,
    Role, Tool, ToolCall, Usage,
};
pub use connection::{ConnectOptions, DEFAULT_SOCKET, ServiceStream, open_service};
pub use decisions::{Action, Decision, Explanation};
pub use errors::AntinetError;
pub use evidence::{
    ConnectionNotOffered, Evidence, EvidenceOfChange, EvidenceSource, WhyNotOffered,
};
pub use import::{
    CompanionImport, FileHeader, ModelImport, ModelQuestion, ModelSource, ModelSourcePart,
    ModelSourcePiece,
};
pub use rerank::{RerankDocument, RerankRequest, RerankResult, RerankUsage, Reranked};
pub use site_home::{default_pulls_folder, default_site_home};
pub use typed::{Question, TypedAnswer, TypedDecision, TypedValue};

use bytes::Bytes;
use connection::{Connection, RequestBody};
use http_body_util::{BodyExt, Full};
use serde::de::DeserializeOwned;

pub struct Client {
    connection: Connection,
    token: Option<String>,
}

const LONGEST_WAIT_FOR_FIGURES: std::time::Duration = std::time::Duration::from_secs(60);
const BETWEEN_LISTINGS: std::time::Duration = std::time::Duration::from_millis(250);

/// The service's code for a request whose session has ended.
const SESSION_ENDED_CODE: &str = "session_ended";

/// A path segment with everything but unreserved characters escaped, so a
/// name such as `largha:v1` or `a/b` stays one segment.
fn segment(name: &str) -> String {
    let mut escaped = String::with_capacity(name.len());
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            escaped.push(char::from(byte));
        } else {
            escaped.push_str(&format!("%{byte:02X}"));
        }
    }
    escaped
}

fn read<T: DeserializeOwned>(body: &Bytes, what: &str) -> Result<T, AntinetError> {
    serde_json::from_slice(body).map_err(|error| AntinetError::Answer(format!("{what}: {error}")))
}

impl Client {
    /// Connects to the options' socket, else `ANET_SOCKET`, else the
    /// platform's default socket or pipe.
    pub async fn connect(options: &ConnectOptions) -> Result<Self, AntinetError> {
        Ok(Self {
            connection: Connection::open(options).await?,
            token: None,
        })
    }

    /// The socket or pipe this client is connected to.
    pub fn socket(&self) -> &str {
        &self.connection.path
    }

    fn build(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Bytes,
    ) -> Result<hyper::Request<RequestBody>, AntinetError> {
        let whole = Full::new(body)
            .map_err(|never| match never {})
            .boxed_unsync();
        self.build_with_body(method, path, headers, whole)
    }

    fn build_with_body(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: RequestBody,
    ) -> Result<hyper::Request<RequestBody>, AntinetError> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        request
            .body(body)
            .map_err(|error| AntinetError::Request(error.to_string()))
    }

    async fn call(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> Result<Bytes, AntinetError> {
        let request = match body {
            Some(body) => {
                let bytes = serde_json::to_vec(body)
                    .map_err(|error| AntinetError::Request(error.to_string()))?;
                self.build(
                    method,
                    path,
                    &[("content-type", "application/json")],
                    bytes.into(),
                )?
            }
            None => self.build(method, path, &[], Bytes::new())?,
        };
        self.connection.exchange(request).await
    }

    /// Any route, with a JSON body; an empty answer is `null`.
    pub async fn request_json(
        &mut self,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, AntinetError> {
        let answer = self.call(method, path, body).await?;
        if answer.is_empty() {
            return Ok(serde_json::Value::Null);
        }
        read(&answer, path)
    }

    /// Any route, with a body of the caller's own type and headers, such as
    /// a model bundle; an empty answer is `null`.
    pub async fn request_bytes(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Vec<u8>,
    ) -> Result<serde_json::Value, AntinetError> {
        let request = self.build(method, path, headers, body.into())?;
        let answer = self.connection.exchange(request).await?;
        if answer.is_empty() {
            return Ok(serde_json::Value::Null);
        }
        read(&answer, path)
    }

    /// Logs the person in on this client's connection.
    pub async fn login(&mut self, name: &str, password: &str) -> Result<(), AntinetError> {
        #[derive(serde::Deserialize)]
        struct LoginAnswer {
            token: String,
        }
        let body = serde_json::json!({ "name": name, "password": password });
        let answer: LoginAnswer = read(
            &self.call("POST", "/v1/login", Some(&body)).await?,
            "a login",
        )?;
        self.token = Some(answer.token);
        Ok(())
    }

    /// Ends the person's session. The service also ends a session itself,
    /// at its idle limit or when an administrator ends it; a logout it
    /// refuses for that reason has nothing left to end, so the token is
    /// forgotten and the refusal returned.
    pub async fn logout(&mut self) -> Result<(), AntinetError> {
        let answered = self.call("POST", "/v1/logout", None).await;
        let session_is_over = match &answered {
            Ok(_) => true,
            Err(error) => error.code() == Some(SESSION_ENDED_CODE),
        };
        if session_is_over {
            self.token = None;
        }
        answered.map(|_answer| ())
    }

    pub async fn chat(&mut self, request: &ChatRequest) -> Result<ChatCompletion, AntinetError> {
        let body = serde_json::to_value(request)
            .map_err(|error| AntinetError::Request(error.to_string()))?;
        read(
            &self
                .call("POST", "/v1/chat/completions", Some(&body))
                .await?,
            "a chat completion",
        )
    }

    /// A streamed chat; read it with `next()` until it returns `None`.
    pub async fn chat_stream(
        &mut self,
        request: &ChatRequest,
    ) -> Result<ChatStream<'_>, AntinetError> {
        let mut body = serde_json::to_value(request)
            .map_err(|error| AntinetError::Request(error.to_string()))?;
        body["stream"] = true.into();
        let bytes =
            serde_json::to_vec(&body).map_err(|error| AntinetError::Request(error.to_string()))?;
        let http = self.build(
            "POST",
            "/v1/chat/completions",
            &[("content-type", "application/json")],
            bytes.into(),
        )?;
        let response = self.connection.send(http).await?;
        if !response.status().is_success() {
            return Err(self.connection.refused(response).await);
        }
        Ok(ChatStream::new(&mut self.connection, response.into_body()))
    }

    /// One vector per text, in the order given.
    pub async fn embeddings(
        &mut self,
        model: &str,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, AntinetError> {
        let body =
            serde_json::json!({ "model": model, "input": texts, "encoding_format": "float" });
        let answer = read(
            &self.call("POST", "/v1/embeddings", Some(&body)).await?,
            "embeddings",
        )?;
        chat::vectors_in_order(answer, texts.len())
    }

    /// Each document's score against the query, best first (specs/0149).
    pub async fn rerank(&mut self, request: &RerankRequest) -> Result<Reranked, AntinetError> {
        let body = serde_json::to_value(request)
            .map_err(|error| AntinetError::Request(format!("the rerank request: {error}")))?;
        read(
            &self.call("POST", "/v1/rerank", Some(&body)).await?,
            "rerank",
        )
    }

    async fn listed(&mut self, path: &str) -> Result<Vec<serde_json::Value>, AntinetError> {
        #[derive(serde::Deserialize)]
        struct Listed {
            data: Vec<serde_json::Value>,
        }
        let answer: Listed = read(&self.call("GET", path, None).await?, path)?;
        Ok(answer.data)
    }

    pub async fn models(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/models").await
    }

    /// The models, once every one that `matters` is listed with what it
    /// takes of the site's memory. The service lists a model it has not
    /// measured yet without that and without what follows from it, such as a
    /// context the machine has room for (specs/0191, MSR-12). A model that
    /// is not measured within a minute is returned as it is listed then.
    pub async fn models_with_figures(
        &mut self,
        matters: impl Fn(&serde_json::Value) -> bool,
    ) -> Result<Vec<serde_json::Value>, AntinetError> {
        let until = std::time::Instant::now() + LONGEST_WAIT_FOR_FIGURES;
        loop {
            let models = self.models().await?;
            let is_waited_for =
                |model: &serde_json::Value| matters(model) && model["estimated_bytes"].is_null();
            if !models.iter().any(is_waited_for) || std::time::Instant::now() >= until {
                return Ok(models);
            }
            tokio::time::sleep(BETWEEN_LISTINGS).await;
        }
    }

    pub async fn load_model(&mut self, name: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json(
            "POST",
            "/v1/models/load",
            Some(&serde_json::json!({ "model": name })),
        )
        .await
    }

    pub async fn unload_model(&mut self, name: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json(
            "POST",
            "/v1/models/unload",
            Some(&serde_json::json!({ "model": name })),
        )
        .await
    }

    /// Unloads the model unless it is answering a request, which the
    /// service then refuses with 409 `model_answering`.
    pub async fn unload_idle_model(
        &mut self,
        name: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        self.request_json(
            "POST",
            "/v1/models/unload",
            Some(&serde_json::json!({ "model": name, "only_when_idle": true })),
        )
        .await
    }

    /// Removes every stored version of the model `name` (specs/0156, CMD-7).
    pub async fn remove_model(&mut self, name: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json("DELETE", &format!("/v1/models/{}", segment(name)), None)
            .await
    }

    /// What the model would take of the site's memory with a context of
    /// `context_tokens`: `estimated_bytes` beside `budget_bytes`
    /// (specs/0171, CDA-13).
    pub async fn judge_model_context(
        &mut self,
        name: &str,
        context_tokens: u32,
    ) -> Result<serde_json::Value, AntinetError> {
        let path = format!("/v1/models/{}/limits/{context_tokens}", segment(name));
        self.request_json("GET", &path, None).await
    }

    /// Gives the model limits of its own from its next load on; the answer
    /// holds the `earlier` ones (specs/0171, CDA-14).
    pub async fn set_model_limits(
        &mut self,
        name: &str,
        limits: &serde_json::Value,
    ) -> Result<serde_json::Value, AntinetError> {
        let path = format!("/v1/models/{}/limits", segment(name));
        self.request_json("PUT", &path, Some(limits)).await
    }

    /// Goes back to the site's limits for the model.
    pub async fn reset_model_limits(
        &mut self,
        name: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        let path = format!("/v1/models/{}/limits", segment(name));
        self.request_json("DELETE", &path, None).await
    }

    pub async fn status(&mut self) -> Result<serde_json::Value, AntinetError> {
        self.request_json("GET", "/v1/status", None).await
    }

    /// The people of an enterprise site and the roles each holds.
    pub async fn people(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/people").await
    }

    /// `roles` are `operator`, `engineer`, `admin` or the standard role names.
    pub async fn add_person(
        &mut self,
        name: &str,
        password: &str,
        roles: &[&str],
    ) -> Result<(), AntinetError> {
        let person = serde_json::json!({ "name": name, "password": password, "roles": roles });
        self.request_json("POST", "/v1/people", Some(&person))
            .await?;
        Ok(())
    }

    /// Replaces the roles the person holds.
    pub async fn set_person_roles(
        &mut self,
        name: &str,
        roles: &[&str],
    ) -> Result<(), AntinetError> {
        let path = format!("/v1/people/{}/roles", segment(name));
        self.request_json("PUT", &path, Some(&serde_json::json!({ "roles": roles })))
            .await?;
        Ok(())
    }

    pub async fn remove_person(&mut self, name: &str) -> Result<(), AntinetError> {
        self.request_json("DELETE", &format!("/v1/people/{}", segment(name)), None)
            .await?;
        Ok(())
    }

    /// The folders and databases the site's models answer from.
    pub async fn connections(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/connections").await
    }

    /// Connects the folder or database file at `path`, a whole path on the
    /// service's machine. `users` is `"everyone"` or a list of names; left
    /// out, a new connection is the caller's alone and an earlier one keeps
    /// its users.
    pub async fn set_connection(
        &mut self,
        name: &str,
        path: &std::path::Path,
        users: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, AntinetError> {
        let connection = serde_json::json!({ "path": path, "users": users });
        self.put_connection(name, &connection).await
    }

    /// Connects what `connection` describes: a `path`, or the `command` of a
    /// program with whole paths and the folders it `reads`; and its `users`.
    pub async fn put_connection(
        &mut self,
        name: &str,
        connection: &serde_json::Value,
    ) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/connections/{}", segment(name));
        self.request_json("PUT", &route, Some(connection)).await
    }

    /// Starts a connected program and answers what it is now: its
    /// `fingerprint`, its `tools`, and the `changes` since it was approved.
    pub async fn connected_program(
        &mut self,
        name: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/connections/{}/program", segment(name));
        self.request_json("GET", &route, None).await
    }

    /// Approves a connected program as it was shown under `fingerprint`.
    pub async fn approve_connection(
        &mut self,
        name: &str,
        fingerprint: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/connections/{}/approve", segment(name));
        let approval = serde_json::json!({ "fingerprint": fingerprint });
        self.request_json("POST", &route, Some(&approval)).await
    }

    pub async fn remove_connection(&mut self, name: &str) -> Result<(), AntinetError> {
        self.request_json(
            "DELETE",
            &format!("/v1/connections/{}", segment(name)),
            None,
        )
        .await?;
        Ok(())
    }

    /// The changes that answers to this caller prepared, waiting, made or
    /// over (specs/0177). Taken over the site's own socket only on a
    /// personal site.
    pub async fn changes(&mut self) -> Result<serde_json::Value, AntinetError> {
        self.request_json("GET", "/v1/changes", None).await
    }

    /// One waiting change with all its contents: its `text`, and the
    /// `digest` that a decision on it names.
    pub async fn change(&mut self, number: u64) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/changes/{number}");
        self.request_json("GET", &route, None).await
    }

    /// What taking a made change back would do, as [`Self::change`] shows it.
    pub async fn change_undo(&mut self, number: u64) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/changes/{number}/undo");
        self.request_json("GET", &route, None).await
    }

    /// Makes the change that was shown under `digest`.
    pub async fn approve_change(
        &mut self,
        number: u64,
        digest: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        self.decide_on_change(number, "approve", digest).await
    }

    pub async fn decline_change(
        &mut self,
        number: u64,
        digest: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        self.decide_on_change(number, "decline", digest).await
    }

    /// Takes back the made change that was shown under `digest`.
    pub async fn undo_change(
        &mut self,
        number: u64,
        digest: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        self.decide_on_change(number, "undo", digest).await
    }

    async fn decide_on_change(
        &mut self,
        number: u64,
        decision: &str,
        digest: &str,
    ) -> Result<serde_json::Value, AntinetError> {
        let route = format!("/v1/changes/{number}/{decision}");
        let shown = serde_json::json!({ "digest": digest });
        self.request_json("POST", &route, Some(&shown)).await
    }

    /// Opens the address for editors on the service's machine, moves it to
    /// `port`, or replaces its key; the answer holds the `key` when one was
    /// made (specs/0172, FIM-36, FIM-38).
    pub async fn open_editor_address(
        &mut self,
        port: Option<u16>,
        new_key: bool,
    ) -> Result<serde_json::Value, AntinetError> {
        let wanted = serde_json::json!({ "port": port, "new_key": new_key });
        self.request_json("PUT", "/v1/editor", Some(&wanted)).await
    }

    /// Closes the address and forgets its key. Answers whether it was open.
    pub async fn close_editor_address(&mut self) -> Result<bool, AntinetError> {
        let answer = self.request_json("DELETE", "/v1/editor", None).await?;
        Ok(answer["closed"] == true)
    }

    pub async fn programs(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/programs").await
    }

    /// Whatever runs as `account`, `{"os": "unix", "uid": 1000}` or
    /// `{"os": "windows", "sid": "S-1-..."}`, signs in as the program.
    pub async fn add_program(
        &mut self,
        name: &str,
        account: &serde_json::Value,
    ) -> Result<(), AntinetError> {
        let program = serde_json::json!({ "name": name, "account": account });
        self.request_json("POST", "/v1/programs", Some(&program))
            .await?;
        Ok(())
    }

    pub async fn remove_program(&mut self, name: &str) -> Result<(), AntinetError> {
        self.request_json("DELETE", &format!("/v1/programs/{}", segment(name)), None)
            .await?;
        Ok(())
    }

    pub async fn tasks(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/tasks").await
    }

    pub async fn load_task(&mut self, task: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json("POST", &format!("/v1/tasks/{}/load", segment(task)), None)
            .await
    }

    pub async fn unload_task(&mut self, task: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json("POST", &format!("/v1/tasks/{}/unload", segment(task)), None)
            .await
    }

    /// The task's decision on one case.
    pub async fn decide(
        &mut self,
        task: &str,
        case: &serde_json::Value,
    ) -> Result<Decision, AntinetError> {
        let path = format!("/v1/tasks/{}/decisions", segment(task));
        let answer: decisions::DecisionAnswer = read(
            &self
                .call("POST", &path, Some(&serde_json::json!({ "case": case })))
                .await?,
            "a decision",
        )?;
        Ok(answer.into())
    }

    /// Waits until the explanation of a decision sent to a person is
    /// written or has failed.
    pub async fn explanation(
        &mut self,
        task: &str,
        decision_id: &str,
    ) -> Result<Explanation, AntinetError> {
        let path = format!(
            "/v1/tasks/{}/decisions/{}/explanation",
            segment(task),
            segment(decision_id)
        );
        read(&self.call("GET", &path, None).await?, "an explanation")
    }

    /// A person's action on a decision.
    pub async fn act(
        &mut self,
        task: &str,
        decision_id: &str,
        action: &Action,
        comment: Option<&str>,
    ) -> Result<(), AntinetError> {
        let path = format!(
            "/v1/tasks/{}/decisions/{}/actions",
            segment(task),
            segment(decision_id)
        );
        let body = serde_json::Value::Object(action.body(comment));
        self.call("POST", &path, Some(&body)).await?;
        Ok(())
    }

    /// The decision records, from and to the given sequence numbers.
    pub async fn records(
        &mut self,
        from_seq: Option<u64>,
        to_seq: Option<u64>,
    ) -> Result<serde_json::Value, AntinetError> {
        let mut query = Vec::new();
        if let Some(from) = from_seq {
            query.push(format!("from_seq={from}"));
        }
        if let Some(to) = to_seq {
            query.push(format!("to_seq={to}"));
        }
        let path = if query.is_empty() {
            "/v1/records".to_string()
        } else {
            format!("/v1/records?{}", query.join("&"))
        };
        self.request_json("GET", &path, None).await
    }

    pub async fn typed_models(&mut self) -> Result<Vec<serde_json::Value>, AntinetError> {
        self.listed("/v1/typed/models").await
    }

    pub async fn load_typed(&mut self, name: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json(
            "POST",
            &format!("/v1/typed/models/{}/load", segment(name)),
            None,
        )
        .await
    }

    pub async fn unload_typed(&mut self, name: &str) -> Result<serde_json::Value, AntinetError> {
        self.request_json(
            "POST",
            &format!("/v1/typed/models/{}/unload", segment(name)),
            None,
        )
        .await
    }

    /// The typed model's answers to the named questions about one state.
    pub async fn decide_typed(
        &mut self,
        model: &str,
        state: &serde_json::Value,
        questions: &[(&str, Question)],
    ) -> Result<TypedDecision, AntinetError> {
        let questions: serde_json::Map<String, serde_json::Value> = questions
            .iter()
            .map(|(name, question)| {
                serde_json::to_value(question).map(|value| ((*name).to_string(), value))
            })
            .collect::<Result<_, _>>()
            .map_err(|error| AntinetError::Request(error.to_string()))?;
        let body = serde_json::json!({ "model": model, "state": state, "questions": questions });
        let answer: typed::TypedDecisionAnswer = read(
            &self.call("POST", "/v1/typed/decide", Some(&body)).await?,
            "a typed decision",
        )?;
        TypedDecision::try_from(answer)
    }

    /// A person's action on one typed answer.
    pub async fn act_typed(
        &mut self,
        model: &str,
        decision_id: &str,
        action: &Action,
        comment: Option<&str>,
    ) -> Result<(), AntinetError> {
        let mut body = action.body(comment);
        body.insert("model".into(), model.into());
        let path = format!("/v1/typed/decisions/{}/actions", segment(decision_id));
        self.call("POST", &path, Some(&serde_json::Value::Object(body)))
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn names_in_paths_are_escaped() {
        assert_eq!(segment("largha:v1"), "largha%3Av1");
        assert_eq!(segment("a/b c"), "a%2Fb%20c");
        assert_eq!(segment("sensor-pattern_1.0~x"), "sensor-pattern_1.0~x");
    }

    #[test]
    fn the_socket_is_the_option_then_the_variable_then_the_default() {
        let given = ConnectOptions {
            socket: Some("/run/given.sock".into()),
            ..ConnectOptions::default()
        };
        assert_eq!(
            given.resolved_socket().unwrap(),
            std::path::PathBuf::from("/run/given.sock")
        );
        // The variable and the default are read from the environment, which
        // the service suites set; checked there (RS-1).
        assert_eq!(
            ConnectOptions::default().connect_timeout,
            Duration::from_secs(10)
        );
        assert_eq!(
            ConnectOptions::default().request_timeout,
            Duration::from_secs(600)
        );
    }

    #[tokio::test]
    async fn a_missing_socket_is_an_error_naming_it() {
        let directory = anet_test_support::private_temp_dir();
        let missing = directory.path().join("missing.sock");
        let options = ConnectOptions {
            socket: Some(missing.clone()),
            ..ConnectOptions::default()
        };
        let Err(error) = Client::connect(&options).await else {
            panic!("a missing socket connected");
        };
        assert!(matches!(error, AntinetError::Connect { .. }), "{error:?}");
        assert!(error.to_string().contains(&missing.display().to_string()));
    }
}
