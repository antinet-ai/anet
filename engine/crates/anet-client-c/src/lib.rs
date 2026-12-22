//! The C interface of the Rust SDK (specs/0059, CPP-1 to CPP-3, CPP-5),
//! declared in `sdk/cpp/include/anet_client.h`.
//!
//! Every function reports failure through its return value (false or null)
//! and, when `error` is not null, an `AnetError` the caller frees with
//! `anet_error_free`; on success `*error` is set to null. Requests and
//! answers are JSON text; a returned string is freed with
//! `anet_string_free`. Each client owns a single-threaded runtime and holds
//! its connection behind a mutex, so calls from several threads queue on the
//! one connection. No panic crosses the boundary.

mod support;

use anet_client::{Action, ChatRequest, Client, ConnectOptions, Question, RerankRequest};
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Mutex;
use support::{
    Failure, StreamCallback, answer, argument, guarded, json, optional_text,
    refuse_inside_stream_callback, text, with_client,
};

pub struct AnetClient {
    runtime: tokio::runtime::Runtime,
    client: Mutex<Client>,
}

pub struct AnetError {
    /// The HTTP status of a refusal; 0 when no answer came.
    status: c_int,
    code: Option<CString>,
    message: CString,
}

impl AnetError {
    pub(crate) fn new(status: c_int, code: Option<CString>, message: CString) -> Self {
        Self {
            status,
            code,
            message,
        }
    }
}

pub type AnetChunkCallback =
    Option<unsafe extern "C" fn(chunk_json: *const c_char, context: *mut c_void)>;

/// Connects to `socket`, else `ANET_SOCKET`, else this account's personal
/// site, else the platform's default.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_connect(
    socket: *const c_char,
    error: *mut *mut AnetError,
) -> *mut AnetClient {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            refuse_inside_stream_callback()?;
            let socket = optional_text(socket, "socket")?.map(PathBuf::from);
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| {
                    argument(format!("could not start the client's runtime: {error}"))
                })?;
            let options = ConnectOptions {
                socket,
                ..ConnectOptions::default()
            };
            let client = runtime.block_on(Client::connect(&options))?;
            Ok(Box::into_raw(Box::new(AnetClient {
                runtime,
                client: Mutex::new(client),
            })))
        })
    }
}

/// Closes the connection, which ends a logged-in person's session.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_free(client: *mut AnetClient) {
    if !client.is_null() {
        // SAFETY: the client came from `anet_client_connect` and is freed once.
        drop(unsafe { Box::from_raw(client) });
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_login(
    client: *mut AnetClient,
    name: *const c_char,
    password: *const c_char,
    error: *mut *mut AnetError,
) -> bool {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, false, || {
            let (name, password) = (text(name, "name")?, text(password, "password")?);
            with_client(client, async |connection| {
                Ok(connection.login(name, password).await.map(|()| true)?)
            })
        })
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_logout(
    client: *mut AnetClient,
    error: *mut *mut AnetError,
) -> bool {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, false, || {
            with_client(client, async |connection| {
                Ok(connection.logout().await.map(|()| true)?)
            })
        })
    }
}

/// Any route: `body_json` may be null; the answer is JSON (`null` when empty).
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_request(
    client: *mut AnetClient,
    method: *const c_char,
    path: *const c_char,
    body_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let (method, path) = (text(method, "method")?, text(path, "path")?);
            let body = optional_text(body_json, "body_json")?
                .map(|body| json(body, "body_json"))
                .transpose()?;
            let value = with_client(client, async |connection| {
                Ok(connection.request_json(method, path, body.as_ref()).await?)
            })?;
            answer(&value)
        })
    }
}

fn chat_request(request_json: &str) -> Result<ChatRequest, Failure> {
    serde_json::from_str(request_json)
        .map_err(|error| argument(format!("request_json is not a chat request: {error}")))
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_chat(
    client: *mut AnetClient,
    request_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let request = chat_request(text(request_json, "request_json")?)?;
            let completion = with_client(client, async |connection| {
                Ok(connection.chat(&request).await?)
            })?;
            answer(&completion)
        })
    }
}

/// Streams a chat, calling `on_chunk` with each chunk's JSON on this thread.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_chat_stream(
    client: *mut AnetClient,
    request_json: *const c_char,
    on_chunk: AnetChunkCallback,
    context: *mut c_void,
    error: *mut *mut AnetError,
) -> bool {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, false, || {
            let request = chat_request(text(request_json, "request_json")?)?;
            let on_chunk = on_chunk.ok_or_else(|| argument("on_chunk is null"))?;
            with_client(client, async |connection| {
                let mut stream = connection.chat_stream(&request).await?;
                while let Some(chunk) = stream.next().await {
                    let chunk = match chunk
                        .map_err(Failure::from)
                        .and_then(|chunk| answer(&chunk))
                    {
                        Ok(chunk) => chunk,
                        Err(failure) => {
                            // The rest of the answer is read and dropped, so
                            // the connection and a person's session on it
                            // outlive this call (specs/0120, LCS-19). The
                            // chunk's failure is the one reported.
                            let _ = stream.finish().await;
                            return Err(failure);
                        }
                    };
                    let callback = StreamCallback::begin();
                    // SAFETY: the caller's callback reads the text during the call.
                    on_chunk(chunk, context);
                    drop(callback);
                    drop(CString::from_raw(chunk));
                }
                Ok(true)
            })
        })
    }
}

/// `texts_json` is a JSON array of strings; the answer is an array of vectors.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_embeddings(
    client: *mut AnetClient,
    model: *const c_char,
    texts_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let model = text(model, "model")?;
            let texts: Vec<String> = serde_json::from_str(text(texts_json, "texts_json")?)
                .map_err(|error| {
                    argument(format!("texts_json is not an array of strings: {error}"))
                })?;
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            let vectors = with_client(client, async |connection| {
                Ok(connection.embeddings(model, &texts).await?)
            })?;
            answer(&vectors)
        })
    }
}

fn rerank_request(request_json: &str) -> Result<RerankRequest, Failure> {
    serde_json::from_str(request_json)
        .map_err(|error| argument(format!("request_json is not a rerank request: {error}")))
}

/// `request_json` holds `query` and `documents`, and optionally `model`,
/// `top_n`, `return_documents`, `max_tokens_per_doc` and `truncate`; the
/// answer is the results, best first.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_rerank(
    client: *mut AnetClient,
    request_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let request = rerank_request(text(request_json, "request_json")?)?;
            let reranked = with_client(client, async |connection| {
                Ok(connection.rerank(&request).await?)
            })?;
            answer(&reranked)
        })
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_decide(
    client: *mut AnetClient,
    task: *const c_char,
    case_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let task = text(task, "task")?;
            let case = json(text(case_json, "case_json")?, "case_json")?;
            let decision = with_client(client, async |connection| {
                Ok(connection.decide(task, &case).await?)
            })?;
            answer(&decision)
        })
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_explanation(
    client: *mut AnetClient,
    task: *const c_char,
    decision_id: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let (task, decision_id) = (text(task, "task")?, text(decision_id, "decision_id")?);
            let explanation = with_client(client, async |connection| {
                Ok(connection.explanation(task, decision_id).await?)
            })?;
            answer(&explanation)
        })
    }
}

unsafe fn action(name: *const c_char, assignee: *const c_char) -> Result<Action, Failure> {
    // SAFETY: as for `text`.
    let (name, assignee) = unsafe { (text(name, "action")?, optional_text(assignee, "assignee")?) };
    Action::named(name, assignee).map_err(argument)
}

/// `action` is `confirm`, `dismiss` or `reassign`; `assignee` is required
/// for `reassign` and must be null otherwise; `comment` may be null.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_act(
    client: *mut AnetClient,
    task: *const c_char,
    decision_id: *const c_char,
    action_name: *const c_char,
    assignee: *const c_char,
    comment: *const c_char,
    error: *mut *mut AnetError,
) -> bool {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, false, || {
            let (task, decision_id) = (text(task, "task")?, text(decision_id, "decision_id")?);
            let (action, comment) = (
                action(action_name, assignee)?,
                optional_text(comment, "comment")?,
            );
            with_client(client, async |connection| {
                Ok(connection
                    .act(task, decision_id, &action, comment)
                    .await
                    .map(|()| true)?)
            })
        })
    }
}

/// `questions_json` is an object of named questions, each of type `choice`,
/// `score` or `noul`; `state_json` is any JSON value.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_decide_typed(
    client: *mut AnetClient,
    model: *const c_char,
    state_json: *const c_char,
    questions_json: *const c_char,
    error: *mut *mut AnetError,
) -> *mut c_char {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, std::ptr::null_mut(), || {
            let model = text(model, "model")?;
            let state = json(text(state_json, "state_json")?, "state_json")?;
            let serde_json::Value::Object(asked) =
                json(text(questions_json, "questions_json")?, "questions_json")?
            else {
                return Err(argument(
                    "questions_json must be an object of named questions",
                ));
            };
            let mut names = Vec::with_capacity(asked.len());
            let mut built = Vec::with_capacity(asked.len());
            for (name, question) in asked {
                built.push(Question::from_json(question).map_err(argument)?);
                names.push(name);
            }
            let questions: Vec<(&str, Question)> =
                names.iter().map(String::as_str).zip(built).collect();
            let decided = with_client(client, async |connection| {
                Ok(connection.decide_typed(model, &state, &questions).await?)
            })?;
            answer(&decided)
        })
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_client_act_typed(
    client: *mut AnetClient,
    model: *const c_char,
    decision_id: *const c_char,
    action_name: *const c_char,
    assignee: *const c_char,
    comment: *const c_char,
    error: *mut *mut AnetError,
) -> bool {
    // SAFETY: the arguments follow the header's contract.
    unsafe {
        guarded(error, false, || {
            let (model, decision_id) = (text(model, "model")?, text(decision_id, "decision_id")?);
            let (action, comment) = (
                action(action_name, assignee)?,
                optional_text(comment, "comment")?,
            );
            with_client(client, async |connection| {
                Ok(connection
                    .act_typed(model, decision_id, &action, comment)
                    .await
                    .map(|()| true)?)
            })
        })
    }
}

/// The HTTP status of a refusal; 0 when no answer came.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_error_status(error: *const AnetError) -> c_int {
    // SAFETY: a non-null error came from this library and is not freed.
    unsafe { error.as_ref() }.map_or(0, |error| error.status)
}

/// The service's code for a refusal, or null.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_error_code(error: *const AnetError) -> *const c_char {
    // SAFETY: as for `anet_error_status`.
    unsafe { error.as_ref() }
        .and_then(|error| error.code.as_ref())
        .map_or(std::ptr::null(), |code| code.as_ptr())
}

/// What failed, in words; never null for an error this library made.
///
/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_error_message(error: *const AnetError) -> *const c_char {
    // SAFETY: as for `anet_error_status`.
    unsafe { error.as_ref() }.map_or(std::ptr::null(), |error| error.message.as_ptr())
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_error_free(error: *mut AnetError) {
    if !error.is_null() {
        // SAFETY: the error came from this library and is freed once.
        drop(unsafe { Box::from_raw(error) });
    }
}

/// # Safety
///
/// Every pointer follows the contract in `sdk/cpp/include/anet_client.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn anet_string_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: the string came from this library and is freed once.
        drop(unsafe { CString::from_raw(text) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_client::{RerankDocument, RerankResult, RerankUsage, Reranked};
    use std::ffi::CStr;

    fn refusal_of(request_json: &str) -> String {
        match rerank_request(request_json) {
            Err(failure) => failure.message,
            Ok(request) => panic!("{request_json} was read as {request:?}"),
        }
    }

    /// specs/0149 RRK-15: a request needs only the query and the documents,
    /// takes the same defaults as the Rust SDK, and refuses a field it does
    /// not name instead of dropping it.
    #[test]
    fn a_rerank_request_takes_the_defaults_and_refuses_unknown_fields() {
        let plain = rerank_request(r#"{"query": "seal", "documents": ["a", "b"]}"#).unwrap();
        assert_eq!(
            plain,
            RerankRequest::new("seal", vec!["a".to_string(), "b".to_string()])
        );
        let full = rerank_request(
            r#"{"model": "bge", "query": "seal", "documents": ["a"], "top_n": 1,
                "return_documents": true, "max_tokens_per_doc": 64, "truncate": false}"#,
        )
        .unwrap();
        assert_eq!(
            full,
            RerankRequest::new("seal", vec!["a".to_string()])
                .model("bge")
                .top_n(1)
                .return_documents()
                .max_tokens_per_doc(64)
                .refuse_long_documents()
        );
        assert!(
            refusal_of(r#"{"query": "seal", "documents": ["a"], "top_k": 1}"#).contains("top_k")
        );
        assert!(refusal_of(r#"{"documents": ["a"]}"#).contains("query"));
        assert!(
            refusal_of(r#"{"query": "seal", "documents": ["a"], "top_n": -1}"#)
                .contains("rerank request")
        );
    }

    /// The answer handed to C is the results as the service wrote them, a
    /// document's text only where it was returned.
    #[test]
    fn the_rerank_answer_leaves_out_text_that_was_not_returned() {
        let reranked = Reranked {
            model: "bge".to_string(),
            results: vec![
                RerankResult {
                    index: 1,
                    relevance_score: 0.5,
                    truncated: false,
                    document: Some(RerankDocument {
                        text: "b".to_string(),
                    }),
                },
                RerankResult {
                    index: 0,
                    relevance_score: 0.25,
                    truncated: true,
                    document: None,
                },
            ],
            usage: RerankUsage {
                prompt_tokens: 9,
                total_tokens: 9,
                truncated_documents: 1,
            },
        };
        let written = answer(&reranked).unwrap();
        // SAFETY: `answer` returned an owned C string, read and freed once here.
        let text = unsafe { CString::from_raw(written) }.into_string().unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            serde_json::json!({
                "model": "bge",
                "results": [
                    {"index": 1, "relevance_score": 0.5, "truncated": false, "document": {"text": "b"}},
                    {"index": 0, "relevance_score": 0.25, "truncated": true}
                ],
                "usage": {"prompt_tokens": 9, "total_tokens": 9, "truncated_documents": 1}
            })
        );
    }

    #[test]
    fn a_rerank_on_a_null_client_fails_with_an_error() {
        let request = CString::new(r#"{"query": "seal", "documents": ["a"]}"#).unwrap();
        let mut error: *mut AnetError = std::ptr::null_mut();
        // SAFETY: a null client is refused before it is read; `error` is ours.
        let reranked =
            unsafe { anet_client_rerank(std::ptr::null_mut(), request.as_ptr(), &mut error) };
        assert!(reranked.is_null());
        // SAFETY: the call wrote an error this library made.
        let message = unsafe { CStr::from_ptr(anet_error_message(error)) };
        assert_eq!(message.to_str().unwrap(), "client is null");
        // SAFETY: the error is freed once.
        unsafe { anet_error_free(error) };
    }
}
