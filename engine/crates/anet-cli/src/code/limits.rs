//! The limits an agent's model is served with (specs/0171, CDA-13, CDA-15):
//! which context the site can hold, and the model loaded with it.

use crate::CliError;
use crate::output::memory_size;
use crate::screen::printable;
use anet_client::{AnetError, Client};
use anet_trust::{ModelLimits, ServeSettings};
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
    AnetError::Answer(format!(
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
    let (agent, least) = (need.agent, need.least_context_tokens);
    let contexts: Vec<u32> = match need.asked {
        Some(asked) => vec![asked],
        None => CONTEXTS.to_vec(),
    };
    let candidates: Vec<u32> = contexts
        .into_iter()
        .filter(|context| *context >= least && u64::from(*context) <= trained_for)
        .collect();
    for context in &candidates {
        if memory_of(client, name, *context).await?.fits() {
            return Ok(Judgement::Fits(limits_with(*context)));
        }
    }
    let reason = match (need.asked, candidates.last()) {
        (_, Some(smallest)) => {
            let memory = memory_of(client, name, *smallest).await?;
            format!(
                "{shown} needs {} at a context of {smallest} tokens{}, and the engine's memory budget is {}",
                memory_size(memory.needed),
                if need.asked.is_none() {
                    format!(", the least {agent} works in")
                } else {
                    String::new()
                },
                memory_size(memory.budget),
            )
        }
        (Some(asked), None) if u64::from(asked) > trained_for => {
            format!("{shown} was trained for a context of {trained_for} tokens, not {asked}")
        }
        (Some(asked), None) => {
            let memory = memory_of(client, name, least).await?;
            format!(
                "a context of {asked} tokens is too small for {agent}, which needs at least {least}; at {least}, {shown} needs {} of the engine's memory budget of {}",
                memory_size(memory.needed),
                memory_size(memory.budget),
            )
        }
        (None, None) => format!(
            "{shown} was trained for a context of {trained_for} tokens, and {agent} needs at least {least}"
        ),
    };
    Ok(Judgement::Refused(reason))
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
    // A context beyond what any model may be served with is no estimate's.
    if context > ServeSettings::MAX_CONTEXT_TOKENS {
        return Err(CliError::Usage(format!(
            "--context is at most {}",
            ServeSettings::MAX_CONTEXT_TOKENS
        )));
    }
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

/// Loads the model with `wanted` and answers with the limits it then runs
/// with (CDA-15). What it stored is put back when the load fails.
pub async fn serve_with(
    client: &mut Client,
    model: &Value,
    wanted: ModelLimits,
    need: &Need<'_>,
) -> Result<ModelLimits, CliError> {
    let name = name_of(model)?;
    let listed = Listed::of(model)?;
    if listed.loaded == Some(wanted) && listed.stored == wanted {
        return Ok(wanted);
    }
    if listed.loaded.is_some_and(|loaded| loaded != wanted) {
        refuse_while_answering(client, name).await?;
    }
    let mut change = None;
    if listed.stored != wanted {
        match client.set_model_limits(name, &as_json(&wanted)?).await {
            Ok(answer) => change = Some(answer),
            Err(error) if error.status() == Some(403) => {
                let stored = listed.stored;
                if stored.context_tokens < need.least_context_tokens {
                    return Err(needs_an_administrator(name, need));
                }
                if listed.loaded == Some(stored) {
                    return Ok(stored);
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
    let loaded = load_again(client, name, listed.loaded.is_some()).await;
    match (loaded, change) {
        (Err(failure), Some(change)) => {
            put_back(client, name, &change["earlier"]).await.map_err(|error| {
                CliError::Failed(format!(
                    "{failure}; and its earlier limits could not be put back: {error}. `anet code --reset {name}` removes the new ones"
                ))
            })?;
            Err(failure)
        }
        (loaded, _) => loaded,
    }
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
        client.unload_model(name).await?;
    }
    let loaded = client.load_model(name).await?;
    Listed::of(&loaded)?
        .loaded
        .ok_or_else(|| unreadable("a model as not loaded that it had just loaded"))
}

async fn put_back(client: &mut Client, name: &str, earlier: &Value) -> Result<(), AnetError> {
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
        need.agent, need.least_context_tokens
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
