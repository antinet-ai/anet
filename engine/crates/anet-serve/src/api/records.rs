//! `GET /v1/records` (specs/0023, VEN-9): the decision, action and
//! explanation records read back under `ReadDecisionRecords`, a bounded
//! range at a time, in the shape the records crate holds them.

use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_records::ReadRecord;
use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, Uri};
use serde::Serialize;
use std::sync::Arc;

#[derive(Debug, Serialize)]
pub struct RecordsResponse {
    pub head: u64,
    pub from_seq: u64,
    pub to_seq: u64,
    pub records: Vec<serde_json::Value>,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The two optional numbers of the query string, read without a query
/// parser: the route takes nothing else.
fn query_numbers(uri: &Uri) -> Result<(Option<u64>, Option<u64>), ServeError> {
    let mut from_seq = None;
    let mut to_seq = None;
    for pair in uri.query().unwrap_or_default().split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| bound("query", format!("{pair:?} is not key=value")))?;
        let number = |field: &'static str| -> Result<u64, ServeError> {
            value
                .parse::<u64>()
                .map_err(|_| bound(field, format!("{value:?} is not a whole number")))
        };
        match key {
            "from_seq" => from_seq = Some(number("from_seq")?),
            "to_seq" => to_seq = Some(number("to_seq")?),
            other => return Err(bound("query", format!("unknown parameter {other:?}"))),
        }
    }
    Ok((from_seq, to_seq))
}

/// One record as the route answers it: the record's own fields with its
/// sequence number and kind.
pub fn record_json(record: ReadRecord) -> Result<serde_json::Value, ServeError> {
    let engine = |error: serde_json::Error| ServeError::Engine(error.to_string());
    let (seq, kind, mut value) = match record {
        ReadRecord::Decision { seq, record } => (
            seq,
            "decision",
            serde_json::to_value(record).map_err(engine)?,
        ),
        ReadRecord::Action { seq, record } => {
            (seq, "action", serde_json::to_value(record).map_err(engine)?)
        }
        ReadRecord::Explanation { seq, record } => (
            seq,
            "explanation",
            serde_json::to_value(record).map_err(engine)?,
        ),
        ReadRecord::BoardReply { seq, id, record } => {
            let mut value = serde_json::to_value(record).map_err(engine)?;
            if let Some(object) = value.as_object_mut() {
                object.insert("id".to_string(), serde_json::json!(id.to_string()));
            }
            (seq, "board_reply", value)
        }
        ReadRecord::Shredded {
            seq,
            event,
            time,
            decision,
            day,
        } => (
            seq,
            "shredded",
            serde_json::json!({
                "event": event,
                "time": time.to_rfc3339(),
                "decision": decision.to_string(),
                "day": day.to_string(),
            }),
        ),
        ReadRecord::Other { seq, event } => (seq, "other", serde_json::json!({ "event": event })),
    };
    let object = value
        .as_object_mut()
        .ok_or_else(|| ServeError::Engine("a record is not an object".to_string()))?;
    object.insert("seq".to_string(), serde_json::json!(seq));
    object.insert("kind".to_string(), serde_json::json!(kind));
    Ok(value)
}

pub async fn read_records(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    uri: Uri,
) -> Result<Json<RecordsResponse>, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let (from_seq, to_seq) = state.refuse_recorded(&session, query_numbers(&uri))?;
    let records = Arc::clone(state.tasks.records()?);
    let head = records.log().head().map_err(ServeError::from)?.seq;
    let limit = u64::from(settings.max_records_per_read);
    let to_seq = to_seq.unwrap_or(head);
    let from_seq = from_seq.unwrap_or_else(|| to_seq.saturating_sub(limit - 1).max(1));
    let range = state.refuse_recorded(&session, {
        if to_seq > head {
            Err(bound(
                "to_seq",
                format!("is past the head, which is {head}"),
            ))
        } else if from_seq == 0 {
            Err(bound("from_seq", "starts at 1"))
        } else if from_seq > to_seq && head > 0 {
            Err(bound("from_seq", "is after to_seq"))
        } else if to_seq.saturating_sub(from_seq) >= limit {
            Err(bound(
                "to_seq",
                format!("at most {limit} records are read at a time"),
            ))
        } else {
            Ok(())
        }
    });
    range?;
    let read = if head == 0 {
        Vec::new()
    } else {
        let session_for_read = session.clone();
        let read =
            tokio::task::spawn_blocking(move || records.read(&session_for_read, from_seq, to_seq))
                .await
                .map_err(|error| ServeError::Engine(format!("the records read failed: {error}")))?
                .map_err(|error| state.settle(&connection, error.into()))?;
        read.into_iter()
            .map(record_json)
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok(Json(RecordsResponse {
        head,
        from_seq,
        to_seq,
        records: read,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_numbers_are_read_and_checked() {
        let uri: Uri = "/v1/records?from_seq=3&to_seq=9".parse().unwrap();
        assert_eq!(query_numbers(&uri).unwrap(), (Some(3), Some(9)));
        let bare: Uri = "/v1/records".parse().unwrap();
        assert_eq!(query_numbers(&bare).unwrap(), (None, None));
        let bad: Uri = "/v1/records?to_seq=nine".parse().unwrap();
        assert!(matches!(
            query_numbers(&bad),
            Err(ServeError::Bound {
                field: "to_seq",
                ..
            })
        ));
        let unknown: Uri = "/v1/records?page=2".parse().unwrap();
        assert!(matches!(
            query_numbers(&unknown),
            Err(ServeError::Bound { field: "query", .. })
        ));
    }
}
