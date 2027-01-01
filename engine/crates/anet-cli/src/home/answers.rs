//! The service's answers as the screen shows them (specs/0199). An answer
//! that does not say what the caller may do is not read with anything
//! filled in: it is one of an older release (TSC-39).

use super::state::{CatalogModel, Connection, Fit, LoadedModel, Status, StoredModel};
use crate::{CliError, models};
use serde_json::Value;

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

/// The status as the screen shows it, or `None` for a service that does
/// not say what the caller may do: one of an older release (TSC-39).
pub(super) fn status_of(answer: &Value) -> Option<Status> {
    let number = |value: &Value| value.as_u64().unwrap_or(0);
    let caller_may = answer["caller_may"]
        .as_array()?
        .iter()
        .map(|action| action.as_str().map(str::to_string))
        .collect::<Option<Vec<String>>>()?;
    Some(Status {
        caller_may,
        session_idle_seconds: answer["session_idle_seconds"].as_u64()?,
        milliseconds_since_the_answer_before: None,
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
    })
}

/// The listing as the screen shows it, or `None` where a model's entry
/// does not say whether the caller may chat with it (TSC-39).
pub(super) fn stored_models(models: &[Value]) -> Option<Vec<StoredModel>> {
    models
        .iter()
        .map(|model| {
            Some(StoredModel {
                name: model["id"].as_str().unwrap_or_default().to_string(),
                kind: models::kind(model).to_string(),
                bytes: model["bytes"].as_u64().unwrap_or(0),
                needs_bytes: model["estimated_bytes"].as_u64(),
                loaded: model["loaded"] == true,
                may_chat: model["may_chat"].as_bool()?,
            })
        })
        .collect()
}

pub(super) fn connections_of(connections: &[Value]) -> Vec<Connection> {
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

pub(super) fn fit_of(answer: &Value) -> Fit {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_status_answer_is_read_with_each_models_own_figures() {
        let status = status_of(&serde_json::json!({
            "budget_bytes": 100, "reserved_bytes": 60, "allow_pull": true,
            "caller_may": ["LoadModel"], "session_idle_seconds": 900,
            "store_free_bytes": 5000,
            "apps": { "address": "http://127.0.0.1:11434", "open": true },
            "loaded": [{ "name": "a\u{1b}[2J", "reserved_bytes": 40, "in_flight": 1,
                         "idle_seconds": 0, "pinned": false, "answer_tokens": 7 }],
        }))
        .expect("a status that says what the caller may do");
        assert_eq!(status.caller_may, ["LoadModel"]);
        assert_eq!(status.session_idle_seconds, 900);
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

    /// TSC-39: an answer of a service that does not say what the caller
    /// may do is not read with anything filled in.
    #[test]
    fn an_answer_without_what_the_caller_may_do_is_not_read() {
        assert_eq!(
            status_of(&serde_json::json!({ "budget_bytes": 100, "loaded": [] })),
            None
        );
        let entry = serde_json::json!({ "id": "a", "bytes": 1, "loaded": false });
        assert_eq!(stored_models(std::slice::from_ref(&entry)), None);
        let mut entry = entry;
        entry["may_chat"] = serde_json::json!(false);
        let models = stored_models(&[entry]).expect("a listing that says it");
        assert!(!models[0].may_chat);
    }
}
