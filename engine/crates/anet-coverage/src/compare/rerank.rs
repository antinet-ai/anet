//! The rerank workload (specs/0149, RRK-12): one query with 20 documents
//! and one with 200, each document up to 256 tokens, sent to each engine's
//! `/v1/rerank` and timed from the request to the whole answer.

use super::CompareError;
use super::client::post_json;
use super::record::{Better, measured};
use super::target::Target;
use super::workloads::WorkloadResults;
use std::collections::BTreeMap;

/// The document counts of the workload's two requests.
pub const DOCUMENT_COUNTS: [usize; 2] = [20, 200];
const QUERY: &str = "Which pump's mechanical seal is leaking and must be replaced before restart?";
/// Words of filler around each document's subject: with the subject this
/// stays under 256 tokens in every vocabulary the comparison meets.
const FILLER_WORDS: usize = 150;

/// The cell a document count's timing is kept under.
pub fn seconds_row(count: usize) -> String {
    format!("rerank_{count}.seconds")
}

/// `count` documents about different equipment, one of which, at a third
/// of the list, answers the query.
pub fn documents(count: usize) -> Vec<String> {
    const EQUIPMENT: [&str; 8] = [
        "the cooling tower fan gearbox",
        "the boiler feed water heater",
        "the conveyor drive motor",
        "the compressed air dryer",
        "the furnace burner management cabinet",
        "the hydraulic press accumulator",
        "the cooling water strainer",
        "the packaging line labeller",
    ];
    const FILLER: [&str; 10] = [
        "inspected",
        "during",
        "the",
        "night",
        "shift",
        "and",
        "logged",
        "with",
        "normal",
        "readings",
    ];
    let relevant = count / 3;
    (0..count)
        .map(|index| {
            let subject = if index == relevant {
                format!(
                    "Pump P-{index} shows a leaking mechanical seal; replace the seal before the pump is restarted."
                )
            } else {
                format!(
                    "Work order {index}: {} was checked and needs no repair.",
                    EQUIPMENT[index % EQUIPMENT.len()]
                )
            };
            let filler: Vec<&str> = (0..FILLER_WORDS)
                .map(|word| FILLER[(word + index) % FILLER.len()])
                .collect();
            format!("{subject} {}.", filler.join(" "))
        })
        .collect()
}

/// One answered rerank: how long it took, and which document scored best.
struct RerankAnswer {
    seconds: f64,
    best_index: u64,
    prompt_tokens: Option<u64>,
}

async fn rerank_once(
    target: &Target,
    model: &str,
    documents: &[String],
) -> Result<RerankAnswer, CompareError> {
    let body = serde_json::json!({
        "model": model,
        "query": QUERY,
        "documents": documents,
        "top_n": documents.len(),
    });
    let posted = post_json(target, "/v1/rerank", &body).await?;
    if posted.status != 200 {
        return Err(CompareError::Request(format!(
            "the engine answered a rerank of {} documents with {}: {}",
            documents.len(),
            posted.status,
            String::from_utf8_lossy(&posted.body)
        )));
    }
    let answer: serde_json::Value = serde_json::from_slice(&posted.body)?;
    let results = answer["results"].as_array().ok_or_else(|| {
        CompareError::Request(format!("the rerank answer holds no results: {answer}"))
    })?;
    if results.len() != documents.len() {
        return Err(CompareError::Request(format!(
            "the rerank answer scored {} documents of {}",
            results.len(),
            documents.len()
        )));
    }
    let mut best: Option<(u64, f64)> = None;
    for result in results {
        let (Some(index), Some(score)) =
            (result["index"].as_u64(), result["relevance_score"].as_f64())
        else {
            return Err(CompareError::Request(format!(
                "a rerank result has no index or score: {result}"
            )));
        };
        if best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((index, score));
        }
    }
    let (best_index, _) =
        best.ok_or_else(|| CompareError::Request("the rerank answer holds no result".to_string()))?;
    Ok(RerankAnswer {
        seconds: posted.seconds,
        best_index,
        prompt_tokens: answer["usage"]["prompt_tokens"].as_u64(),
    })
}

/// A rerank of two documents, the probe that tells the engine is serving.
pub async fn probe(target: &Target, model: &str) -> Result<u16, CompareError> {
    let body = serde_json::json!({
        "model": model,
        "query": QUERY,
        "documents": ["The pump seal leaks.", "The night shift rota."],
    });
    Ok(post_json(target, "/v1/rerank", &body).await?.status)
}

/// Every recorded rerank of every round, by document count.
#[derive(Default)]
pub struct RerankSamples {
    seconds: BTreeMap<usize, Vec<f64>>,
    misranked: BTreeMap<usize, usize>,
    prompt_tokens: BTreeMap<usize, u64>,
}

impl RerankSamples {
    /// One warm-up pass of both requests, then the recorded pass.
    pub async fn take_round(&mut self, target: &Target, model: &str) -> Result<(), CompareError> {
        for count in DOCUMENT_COUNTS {
            rerank_once(target, model, &documents(count)).await?;
        }
        for count in DOCUMENT_COUNTS {
            let answer = rerank_once(target, model, &documents(count)).await?;
            self.seconds.entry(count).or_default().push(answer.seconds);
            if answer.best_index != (count / 3) as u64 {
                *self.misranked.entry(count).or_default() += 1;
            }
            if let Some(tokens) = answer.prompt_tokens {
                self.prompt_tokens.insert(count, tokens);
            }
        }
        Ok(())
    }

    pub fn summarise(self) -> WorkloadResults {
        let mut results = WorkloadResults {
            cells: BTreeMap::new(),
            notes: BTreeMap::new(),
        };
        for count in DOCUMENT_COUNTS {
            let seconds = self.seconds.get(&count).cloned().unwrap_or_default();
            results
                .cells
                .insert(seconds_row(count), measured(&seconds, "s", Better::Lower));
            let misranked = self.misranked.get(&count).copied().unwrap_or(0);
            results.notes.insert(
                format!("rerank_{count}.relevant_document_first"),
                format!(
                    "in {} of {} passes",
                    seconds.len() - misranked,
                    seconds.len()
                ),
            );
            if let Some(tokens) = self.prompt_tokens.get(&count) {
                results
                    .notes
                    .insert(format!("rerank_{count}.prompt_tokens"), tokens.to_string());
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One document answers the query, at a third of the list, and every
    /// document is distinct.
    #[test]
    fn the_documents_hold_one_answer_each_distinct() {
        for count in DOCUMENT_COUNTS {
            let documents = documents(count);
            assert_eq!(documents.len(), count);
            let answers: Vec<usize> = documents
                .iter()
                .enumerate()
                .filter(|(_, document)| document.contains("leaking mechanical seal"))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(answers, vec![count / 3]);
            let distinct: std::collections::BTreeSet<&String> = documents.iter().collect();
            assert_eq!(distinct.len(), count);
            assert!(
                documents
                    .iter()
                    .all(|document| document.split_whitespace().count() <= FILLER_WORDS + 20)
            );
        }
    }
}
