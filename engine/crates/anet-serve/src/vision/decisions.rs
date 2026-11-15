//! Each alarm the vision worker pushes, recorded as a decision with the
//! models that raised it (specs/0034, VDE-3 and VDE-4).

use anet_records::{Answer, DecisionInput, DecisionRecords, InputReference, ModelReference};
use anet_trust::Sha256Digest;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDecision {
    models: Vec<WireModel>,
    confidence: Option<f64>,
    /// The threshold the most confident target passed (specs/0040, VEV-6).
    threshold: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireModel {
    code: String,
    digest: String,
    version: u64,
}

/// What a decision is recorded against: the bundles handed to this worker
/// with their versions, and the worker's executable.
pub(crate) struct DecisionSource {
    pub records: std::sync::Arc<DecisionRecords>,
    pub handed: HashMap<Sha256Digest, u64>,
    pub runtime_digest: Sha256Digest,
}

fn text_field<'a>(event: &'a serde_json::Value, name: &str) -> Result<&'a str, String> {
    event
        .get(name)
        .and_then(serde_json::Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("an alarm without its {name}"))
}

impl DecisionSource {
    /// Records the alarm in `event`, if it is one, and puts the decision's
    /// id, or the reason it could not be written, in place of what the
    /// worker sent. An `Err` is a protocol violation.
    pub(crate) fn record_alarm(
        &self,
        bytes: &[u8],
        event: &mut serde_json::Value,
        now: DateTime<Utc>,
    ) -> Result<(), String> {
        let Some(wire) = event.get_mut("decision").map(serde_json::Value::take) else {
            return Ok(());
        };
        let wire: WireDecision = serde_json::from_value(wire)
            .map_err(|error| format!("an alarm's decision is malformed: {error}"))?;
        if [wire.confidence, wire.threshold]
            .into_iter()
            .flatten()
            .any(|value| !(0.0..=1.0).contains(&value))
        {
            return Err("an alarm's confidence or threshold is outside 0 to 1".to_string());
        }
        let mut models = Vec::with_capacity(wire.models.len());
        for model in &wire.models {
            let digest: Sha256Digest = model
                .digest
                .parse()
                .map_err(|_| format!("model {} has no valid digest", model.code))?;
            if self.handed.get(&digest) != Some(&model.version) {
                return Err(format!(
                    "model {} names bundle {digest} v{}, which was not handed to the worker",
                    model.code, model.version
                ));
            }
            models.push(ModelReference {
                digest,
                version: model.version,
            });
        }
        let Some(first) = models.first().cloned() else {
            return Err("an alarm names no model".to_string());
        };
        let algorithm = text_field(event, "algorithmCode")?;
        let channel = text_field(event, "videoChannelId")?;
        let message = text_field(event, "messageId")?;
        let category = text_field(event, "category")?;
        let input = DecisionInput {
            time: now,
            input: InputReference {
                task: format!("vision:{algorithm}"),
                reference: format!("{channel}/{message}"),
                digest: Sha256Digest::of_bytes(bytes),
            },
            model_digest: first.digest,
            model_version: first.version,
            further_models: models[1..].to_vec(),
            runtime_digest: self.runtime_digest,
            answer: Answer {
                is_real: true,
                urgency: category.to_string(),
                assignee: None,
            },
            confidence: wire.confidence,
            threshold: wire.threshold,
            sent_to_person: true,
        };
        let named: Vec<serde_json::Value> = wire
            .models
            .iter()
            .map(|model| {
                serde_json::json!({"code": model.code, "digest": model.digest, "version": model.version})
            })
            .collect();
        event["decision"] = match self.records.record_decision(input) {
            Ok(id) => serde_json::json!({ "id": id.to_string(), "models": named }),
            Err(error) => {
                tracing::error!(%error, "a vision alarm could not be recorded; it is published unrecorded");
                serde_json::json!({ "error": error.to_string() })
            }
        };
        Ok(())
    }
}
