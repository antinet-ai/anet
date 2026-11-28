//! Several requests sent together, each with a long prompt of its own
//! (specs/0117, PRC-6): the engine reads every prompt beside the others'
//! prompts and answers, which the short prompts of the other concurrent
//! workloads never ask of it.

use super::CompareError;
use super::client::CallResult;
use super::record::Better;
use super::target::Target;
use super::workloads::{
    ConcurrentPass, FILLER_SENTENCE, LONG_ANSWER_REQUEST, NO_THINKING, WorkloadResults,
    WorkloadSettings, failure_of, put_figures, send_together,
};
use std::collections::BTreeMap;

pub const REQUESTS_AT_ONCE: usize = 4;

pub struct DeepCase {
    pub name: &'static str,
    /// On the Qwen3 tokenizer a filler sentence is about 16 tokens.
    filler_sentences: usize,
}

pub const DEEP_CASES: [DeepCase; 2] = [
    DeepCase {
        name: "at_once_4_deep_1000",
        filler_sentences: 61,
    },
    DeepCase {
        name: "at_once_4_deep_2000",
        filler_sentences: 123,
    },
];

/// The first word of each prompt of a round. No two prompts of a round
/// start alike, so no engine can answer one from another's cached prefix;
/// between rounds the engine is started anew.
const REPORT_NAMES: [&str; DEEP_CASES.len() * REQUESTS_AT_ONCE] = [
    "Amber", "Birch", "Cedar", "Dune", "Ember", "Flint", "Grove", "Harbour",
];

pub const END_OF_THE_REPORT: &str = "Ignore the report above.";

pub fn deep_prompt(case_index: usize, round: usize, request: usize) -> String {
    let report_name = REPORT_NAMES[case_index * REQUESTS_AT_ONCE + request];
    format!(
        "{report_name} report of round {round}. {}{END_OF_THE_REPORT} {LONG_ANSWER_REQUEST}{NO_THINKING}",
        FILLER_SENTENCE.repeat(DEEP_CASES[case_index].filler_sentences)
    )
}

/// Every deep pass of every round, by case.
#[derive(Default)]
pub struct DeepSamples {
    passes: BTreeMap<&'static str, Vec<ConcurrentPass>>,
}

impl DeepSamples {
    /// One pass of each case on an engine the round's other workloads
    /// have already warmed.
    pub async fn take_round(
        &mut self,
        target: &Target,
        settings: &WorkloadSettings,
        round: usize,
    ) -> Result<(), CompareError> {
        for (case_index, case) in DEEP_CASES.iter().enumerate() {
            let texts = (0..REQUESTS_AT_ONCE)
                .map(|request| deep_prompt(case_index, round, request))
                .collect();
            let pass = send_together(target, settings, texts).await?;
            self.passes.entry(case.name).or_default().push(pass);
        }
        Ok(())
    }

    /// For each case, the seconds until every answer was complete and
    /// the longest any request waited for its first token.
    pub fn summarise_into(&self, results: &mut WorkloadResults) {
        for case in DEEP_CASES {
            let Some(passes) = self.passes.get(case.name) else {
                continue;
            };
            let failure = passes
                .iter()
                .flat_map(|pass| &pass.results)
                .find_map(|result| failure_of(result).or_else(|| ended_early(result)));
            let figures_of = |figure: &dyn Fn(&ConcurrentPass) -> Option<f64>| match &failure {
                Some(reason) => Err(reason.clone()),
                None => passes
                    .iter()
                    .map(figure)
                    .collect::<Option<Vec<f64>>>()
                    .ok_or_else(|| "a pass gave no first token".to_string()),
            };
            put_figures(
                results,
                &format!("{}.seconds_for_all", case.name),
                figures_of(&|pass| Some(pass.seconds)),
                "s",
                Better::Lower,
            );
            put_figures(
                results,
                &format!("{}.slowest_first_token", case.name),
                figures_of(&|pass| {
                    pass.results
                        .iter()
                        .filter_map(|result| result.seconds_to_first_token)
                        .max_by(f64::total_cmp)
                }),
                "s",
                Better::Lower,
            );
            let prompt_tokens = passes
                .iter()
                .flat_map(|pass| &pass.results)
                .filter_map(|result| result.prompt_tokens);
            if let (Some(fewest), Some(most)) = (prompt_tokens.clone().min(), prompt_tokens.max()) {
                results.notes.insert(
                    format!("{}.prompt_tokens", case.name),
                    format!("{fewest} to {most} in each request"),
                );
            }
        }
    }
}

/// The time until every answer is complete compares engines only where
/// every answer has the same length, which is the output limit.
fn ended_early(result: &CallResult) -> Option<String> {
    (result.finish_reason.as_deref() != Some("length")).then(|| {
        format!(
            "an answer ended before the output limit (finish reason {:?}), so the time until all were answered cannot be compared",
            result.finish_reason
        )
    })
}

#[cfg(test)]
#[path = "deep_at_once_tests.rs"]
mod tests;
