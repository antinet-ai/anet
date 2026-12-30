//! The limits an agent's model is served with (specs/0171, CDA-13, CDA-15):
//! which context the site can hold, and the model loaded with it.

use crate::models::cache_notice;
use crate::output::memory_size;
use crate::screen::printable;
use crate::{CliError, Options, connect};
use anet_trust::ModelLimits;
use antinet::{AntinetError, Client};
use serde_json::Value;

/// Tried in this order where the person names no context.
const CONTEXTS: [u32; 3] = [65_536, 49_152, LEAST_CONTEXT_TOKENS];
pub const LEAST_CONTEXT_TOKENS: u32 = 32_768;
/// The part of the context one answer may take.
const ANSWER_SHARE: u32 = 8;
/// An agent's task takes hundreds of steps, each a call and its result.
const MAX_MESSAGES: u32 = 4096;
const MAX_TOOLS: u32 = 128;

/// What the person or program that uses the model needs of its context.
#[derive(Clone, Copy)]
pub struct Need<'a> {
    pub agent: &'a str,
    pub least_context_tokens: u32,
    /// The context the person named.
    pub asked: Option<u32>,
}

impl Need<'_> {
    fn at_least(&self) -> u32 {
        self.asked.unwrap_or(self.least_context_tokens)
    }
}

/// Whether having the model run with `wanted` takes it from a context it
/// is running with.
pub fn changes_a_running_context(model: &Value, wanted: &ModelLimits) -> bool {
    model["loaded"] == true && model["limits"]["context_tokens"] != wanted.context_tokens
}

pub enum Judgement {
    Fits(ModelLimits),
    /// Why no context will do, for the person.
    Refused(String),
}

impl Judgement {
    pub fn into_limits(self) -> Result<ModelLimits, CliError> {
        match self {
            Self::Fits(limits) => Ok(limits),
            Self::Refused(reason) => Err(CliError::Failed(reason)),
        }
    }
}

fn limits_with(context_tokens: u32) -> ModelLimits {
    ModelLimits {
        context_tokens,
        max_response_tokens: context_tokens / ANSWER_SHARE,
        max_messages: MAX_MESSAGES,
        max_tools: MAX_TOOLS,
    }
}

pub fn name_of(model: &Value) -> Result<&str, CliError> {
    model["id"]
        .as_str()
        .ok_or_else(|| unreadable("a model without a name"))
}

fn unreadable(what: &str) -> CliError {
    AntinetError::Answer(format!(
        "the service listed {what}; restart it so that it runs this release"
    ))
    .into()
}

/// The largest context that will do, judged by the site for its own machine
/// and against its whole budget, so that the answer does not depend on what
/// else is loaded (CDA-13). Changes nothing.
pub async fn judge(
    client: &mut Client,
    model: &Value,
    need: &Need<'_>,
) -> Result<Judgement, CliError> {
    let name = name_of(model)?;
    let shown = printable(name);
    let trained_for = model["context_length"]
        .as_u64()
        .ok_or_else(|| unreadable(&format!("{shown} without the context it was trained for")))?;
    let mut memories = Vec::new();
    for context in contexts_to_judge(need, trained_for) {
        memories.push((context, memory_of(client, name, context).await?));
    }
    Ok(judgement(&shown, trained_for, need, &memories))
}

/// The contexts that may do, largest first; the least one where the person
/// named one that is too small, so that the refusal can say what it needs.
fn contexts_to_judge(need: &Need<'_>, trained_for: u64) -> Vec<u32> {
    let least = need.least_context_tokens;
    let wanted = match need.asked {
        Some(asked) => vec![asked.max(least)],
        None => CONTEXTS.to_vec(),
    };
    wanted
        .into_iter()
        .filter(|context| *context >= least && u64::from(*context) <= trained_for)
        .collect()
}

fn judgement(
    shown: &str,
    trained_for: u64,
    need: &Need<'_>,
    memories: &[(u32, Memory)],
) -> Judgement {
    let (agent, least) = (need.agent, need.least_context_tokens);
    let Some((smallest, memory)) = memories.last() else {
        return Judgement::Refused(match need.asked {
            Some(asked) => {
                format!("{shown} was trained for a context of {trained_for} tokens, not {asked}")
            }
            None => format!(
                "{shown} was trained for a context of {trained_for} tokens, and {agent} needs at least {least}"
            ),
        });
    };
    let (needed, budget) = (memory_size(memory.needed), memory_size(memory.budget));
    if let Some(asked) = need.asked.filter(|asked| *asked < least) {
        return Judgement::Refused(format!(
            "a context of {asked} tokens is too small for {agent}, which needs at least {least}; at {least}, {shown} needs {needed} of the engine's memory budget of {budget}"
        ));
    }
    if let Some((context, _)) = memories.iter().find(|(_, memory)| memory.fits()) {
        return Judgement::Fits(limits_with(*context));
    }
    let why_this_context = match need.asked {
        Some(_) => String::new(),
        None => format!(", the least {agent} works in"),
    };
    Judgement::Refused(format!(
        "{shown} needs {needed} at a context of {smallest} tokens{why_this_context}, and the engine's memory budget is {budget}"
    ))
}

struct Memory {
    needed: u64,
    budget: u64,
}

impl Memory {
    fn fits(&self) -> bool {
        self.needed <= self.budget
    }
}

async fn memory_of(client: &mut Client, name: &str, context: u32) -> Result<Memory, CliError> {
    let judged = client.judge_model_context(name, context).await?;
    match (
        judged["estimated_bytes"].as_u64(),
        judged["budget_bytes"].as_u64(),
    ) {
        (Some(needed), Some(budget)) => Ok(Memory { needed, budget }),
        _ => Err(unreadable("an estimate without its figures")),
    }
}

/// What the listing says of a model's limits.
struct Listed {
    /// Those a load would give it now.
    stored: ModelLimits,
    /// Those it runs with, when it is loaded.
    loaded: Option<ModelLimits>,
}

impl Listed {
    fn of(model: &Value) -> Result<Self, CliError> {
        let read = |field: &str| -> Result<Option<ModelLimits>, CliError> {
            serde_json::from_value(model[field].clone())
                .map_err(|_| unreadable("a model without readable limits"))
        };
        let current = read("limits")?.ok_or_else(|| unreadable("a model without limits"))?;
        Ok(Self {
            stored: read("limits_when_loaded_again")?.unwrap_or(current),
            loaded: (model["loaded"] == true).then_some(current),
        })
    }
}

/// Has the model run with `wanted` and answers with the limits it then runs
/// with (CDA-15). A model that runs with them already is not loaded again,
/// whatever is stored for its next load, and no answer in progress is cut.
/// What was stored before is put back when the load fails.
pub async fn serve_with(
    client: &mut Client,
    options: &Options,
    model: &Value,
    wanted: ModelLimits,
    need: &Need<'_>,
) -> Result<ModelLimits, CliError> {
    let name = name_of(model)?;
    let listed = Listed::of(model)?;
    let runs_as_wanted = listed.loaded == Some(wanted);
    if listed.loaded.is_some() && !runs_as_wanted {
        refuse_while_answering(client, name).await?;
    }
    let mut change = None;
    if listed.stored != wanted {
        match client.set_model_limits(name, &as_json(&wanted)?).await {
            Ok(answer) => change = Some(answer),
            Err(error) if error.status() == Some(403) => {
                let stored = listed.stored;
                if !runs_as_wanted && stored.context_tokens < need.at_least() {
                    return Err(needs_an_administrator(name, need));
                }
                if listed.loaded == Some(stored) {
                    return Ok(stored);
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
    if runs_as_wanted {
        return Ok(wanted);
    }
    let loaded = load_again(client, name, listed.loaded.is_some())
        .await
        .and_then(|limits| {
            if limits.context_tokens < need.at_least() {
                return Err(got_too_little(name, need, &limits));
            }
            Ok(limits)
        });
    match (loaded, change) {
        (Err(failure), Some(change)) => {
            put_back(options, name, &change["earlier"]).await.map_err(|error| {
                CliError::Failed(format!(
                    "{failure}; and its earlier limits could not be put back: {error}. `anet code --reset {name}` removes the new ones"
                ))
            })?;
            Err(failure)
        }
        (loaded, _) => loaded,
    }
}

/// The service gives a model less than it is listed with where others hold
/// the memory (specs/0182, RFW-3).
fn got_too_little(name: &str, need: &Need<'_>, limits: &ModelLimits) -> CliError {
    CliError::Failed(format!(
        "{} needs a context of at least {} tokens, and {} got {} beside the models in use; `anet ps` shows them",
        need.agent,
        need.at_least(),
        printable(name),
        limits.context_tokens
    ))
}

fn as_json(limits: &ModelLimits) -> Result<Value, CliError> {
    serde_json::to_value(limits)
        .map_err(|error| CliError::Failed(format!("the model's limits: {error}")))
}

async fn refuse_while_answering(client: &mut Client, name: &str) -> Result<(), CliError> {
    let status = client.status().await?;
    let is_answering = status["loaded"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|running| {
            running["name"] == name && running["in_flight"].as_u64().is_some_and(|n| n > 0)
        });
    if !is_answering {
        return Ok(());
    }
    Err(CliError::Failed(format!(
        "{} is answering another request and would have to be loaded again with a longer context; try again when it is done",
        printable(name)
    )))
}

async fn load_again(
    client: &mut Client,
    name: &str,
    is_loaded: bool,
) -> Result<ModelLimits, CliError> {
    if is_loaded {
        client.unload_idle_model(name).await?;
    }
    let loaded = client.load_model(name).await?;
    if let Some(notice) = cache_notice(Some(&loaded)) {
        eprintln!("anet: {notice}");
    }
    Listed::of(&loaded)?
        .loaded
        .ok_or_else(|| unreadable("a model as not loaded that it had just loaded"))
}

/// On a connection of its own, since the failed load may have taken the
/// other one with it.
async fn put_back(options: &Options, name: &str, earlier: &Value) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    if earlier.is_null() {
        client.reset_model_limits(name).await?;
    } else {
        client.set_model_limits(name, earlier).await?;
    }
    Ok(())
}

fn needs_an_administrator(name: &str, need: &Need<'_>) -> CliError {
    let context = need
        .asked
        .map_or(String::new(), |context| format!(" --context {context}"));
    CliError::Failed(format!(
        "{} needs a context of at least {} tokens, and your account may not change what {name} is served with. An administrator does it once with: anet code --prepare {name}{context} --as <administrator>",
        need.agent,
        need.at_least()
    ))
}

/// `anet code --prepare`: stored for the model's next load.
pub async fn prepare(
    client: &mut Client,
    model: &Value,
    need: &Need<'_>,
) -> Result<ModelLimits, CliError> {
    let wanted = judge(client, model, need).await?.into_limits()?;
    client
        .set_model_limits(name_of(model)?, &as_json(&wanted)?)
        .await?;
    Ok(wanted)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model's need in tenths of a GiB at 32,768, 49,152 and 65,536.
    struct Model {
        trained_for: u64,
        needs: [u64; 3],
    }

    const TRAINED_SHORT: Model = Model {
        trained_for: 40_960,
        needs: [96, 0, 0],
    };
    const MIDDLE: Model = Model {
        trained_for: 128_000,
        needs: [78, 90, 102],
    };
    const LARGE: Model = Model {
        trained_for: 131_072,
        needs: [179, 207, 235],
    };
    /// What the engine gets of 7,351 MiB, 16 GB and 32 GB.
    const BUDGETS: [u64; 3] = [54, 120, 240];

    fn tenths_of_a_gib(tenths: u64) -> u64 {
        (tenths << 30) / 10
    }

    fn judged(model: &Model, budget: u64, asked: Option<u32>) -> Judgement {
        let need = Need {
            agent: "The agent",
            least_context_tokens: LEAST_CONTEXT_TOKENS,
            asked,
        };
        let memories: Vec<(u32, Memory)> = contexts_to_judge(&need, model.trained_for)
            .into_iter()
            .map(|context| {
                let place = CONTEXTS.iter().rev().position(|known| *known == context);
                let memory = Memory {
                    needed: tenths_of_a_gib(model.needs[place.unwrap()]),
                    budget: tenths_of_a_gib(budget),
                };
                (context, memory)
            })
            .collect();
        judgement("small", model.trained_for, &need, &memories)
    }

    fn reason_of(judgement: Judgement) -> String {
        judgement.into_limits().unwrap_err().to_string()
    }

    #[test]
    fn each_machine_gets_the_largest_context_it_holds() {
        for (model, chosen) in [
            (&TRAINED_SHORT, [None, Some(32_768), Some(32_768)]),
            (&MIDDLE, [None, Some(65_536), Some(65_536)]),
            (&LARGE, [None, None, Some(65_536)]),
        ] {
            for (budget, context) in BUDGETS.into_iter().zip(chosen) {
                let limits = judged(model, budget, None).into_limits().ok();
                assert_eq!(limits, context.map(limits_with), "{budget}");
            }
        }
        let between = judged(&MIDDLE, 100, None).into_limits().unwrap();
        assert_eq!(between.context_tokens, 49_152);
        assert_eq!(between.max_response_tokens, 6144);
        let named = judged(&MIDDLE, 120, Some(49_152)).into_limits().unwrap();
        assert_eq!(named.context_tokens, 49_152);
    }

    #[test]
    fn a_refusal_says_what_is_missing() {
        for (judgement, stated) in [
            (
                judged(&MIDDLE, 54, None),
                ["7.8 GB at a context of 32768", "least The agent", "5.4 GB"],
            ),
            (
                judged(&MIDDLE, 100, Some(65_536)),
                [
                    "10 GB",
                    "at a context of 65536 tokens, and",
                    "budget is 10 GB",
                ],
            ),
            (
                judged(&MIDDLE, 120, Some(16_384)),
                ["16384 tokens is too small", "7.8 GB", "12 GB"],
            ),
            (
                judged(&TRAINED_SHORT, 120, Some(65_536)),
                ["trained for", "40960", "not 65536"],
            ),
        ] {
            let reason = reason_of(judgement);
            for part in stated {
                assert!(reason.contains(part), "{part}: {reason}");
            }
        }
    }
}
