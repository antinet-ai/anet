//! `anet code` (specs/0171): another maker's coding agent, started in this
//! terminal on a model the site serves. The agent's own configuration is
//! neither read nor written; what it needs holds for the one run.

mod agent;
mod bridge;
mod claude;
mod codex;
mod limits;
mod run_file;

use crate::chat::commands::is_for_completion_only;
use crate::models::table;
use crate::output::{memory_size, print_line};
use crate::release::is_release_build;
use crate::screen::printable;
use crate::service_control::{ensure_own_service, ensure_site};
use crate::{CliError, Options, connect, local_name, parse_number, private_folders, pull};
use agent::{Agent, Installed, Launch, ProvenModel, written};
use anet_client::Client;
use anet_trust::{ModelLimits, ServeSettings};
use bridge::Bridge;
use limits::{Judgement, LEAST_CONTEXT_TOKENS, Need, name_of};
use run_file::RunFile;
use serde_json::Value;

const AGENTS: [&Agent; 2] = [&claude::CLAUDE, &codex::CODEX];

const USAGE: &str = "anet code takes an agent and at most one model, as in `anet code claude qwen3:4b`; what comes after `--` goes to the agent";

/// Below it, the prompts of an agent's every tool leave too little room.
const ROOM_FOR_EVERY_TOOL: u32 = 49_152;

#[derive(Debug, Default)]
struct Request {
    /// The agent and the model, or neither.
    words: Vec<String>,
    context: Option<u32>,
    prepare: Option<String>,
    reset: Option<String>,
    shared: Vec<String>,
    for_agent: Vec<String>,
}

impl Request {
    /// The shared options are read by `Options`, which knows none of this
    /// command's own and would take the agent's for its own.
    fn parse(arguments: &[String]) -> Result<Self, CliError> {
        let end = arguments
            .iter()
            .position(|argument| argument == "--")
            .unwrap_or(arguments.len());
        let mut request = Self {
            for_agent: arguments.iter().skip(end + 1).cloned().collect(),
            ..Self::default()
        };
        let mut own = arguments[..end].iter();
        while let Some(argument) = own.next() {
            let mut value = || {
                own.next()
                    .cloned()
                    .ok_or_else(|| CliError::Usage(format!("{argument} needs a value")))
            };
            match argument.as_str() {
                "--context" => request.context = Some(parse_number("--context", &value()?)?),
                "--prepare" => request.prepare = Some(value()?),
                "--reset" => request.reset = Some(value()?),
                _ => request.shared.push(argument.clone()),
            }
        }
        Ok(request)
    }
}

pub async fn code(arguments: &[String]) -> Result<(), CliError> {
    let mut request = Request::parse(arguments)?;
    let mut options = Options::parse(&request.shared)?;
    request.words = std::mem::take(&mut options.positional);
    let words: Vec<&str> = request.words.iter().map(String::as_str).collect();
    match (&request.prepare, &request.reset, words.as_slice()) {
        (Some(model), None, []) => prepare(&options, model, request.context).await,
        (None, Some(model), []) if request.context.is_none() => reset(&options, model).await,
        (None, None, []) if request.context.is_none() => list_agents().await,
        (None, None, [agent, model @ ..]) if model.len() <= 1 => {
            let agent = agent_named(agent)?;
            may_start(agent, is_release_build())?;
            if options.person.is_some() {
                return Err(CliError::Usage(
                    "an agent asks the site as this computer account, so --as goes with --prepare and --reset only".to_string(),
                ));
            }
            (agent.check_arguments)(&request.for_agent)?;
            run(&options, agent, model.first().copied(), &request).await
        }
        _ => Err(CliError::Usage(USAGE.to_string())),
    }
}

fn agent_named(name: &str) -> Result<&'static Agent, CliError> {
    AGENTS
        .into_iter()
        .find(|agent| agent.command == name)
        .ok_or_else(|| {
            let known: Vec<&str> = AGENTS.iter().map(|agent| agent.command).collect();
            CliError::Usage(format!(
                "anet code starts {}, not {name:?}",
                known.join(" and ")
            ))
        })
}

/// CDA-24: a release starts no agent that no local model has been shown to
/// do its work with.
fn may_start(agent: &Agent, in_a_release: bool) -> Result<(), CliError> {
    if in_a_release && agent.proven_with.is_none() {
        return Err(CliError::Failed(format!(
            "this release does not start {} yet, because no local model has been recorded as finishing a coding task with it",
            agent.title
        )));
    }
    Ok(())
}

/// Whether help names the command.
pub fn is_offered() -> bool {
    AGENTS
        .iter()
        .any(|agent| may_start(agent, is_release_build()).is_ok())
}

async fn list_agents() -> Result<(), CliError> {
    let mut rows = Vec::new();
    for agent in AGENTS {
        let state = if may_start(agent, is_release_build()).is_err() {
            "not started by this release yet".to_string()
        } else {
            match agent.find().await? {
                Some(Installed {
                    version: Some(version),
                    ..
                }) => format!("installed, {}", written(version)),
                Some(_) => "installed".to_string(),
                None => format!("not installed; see {}", agent.installation_page),
            }
        };
        rows.push(vec![
            format!("anet code {}", agent.command),
            agent.title.to_string(),
            state,
        ]);
    }
    print_line(table(&["COMMAND", "AGENT", ""], &rows))
}

async fn prepare(options: &Options, model: &str, context: Option<u32>) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    let mut client = connect(options).await?;
    let name = local_name(model);
    let listed = listed_model(&mut client, &name).await?;
    let need = Need {
        agent: "a coding agent",
        least_context_tokens: LEAST_CONTEXT_TOKENS,
        asked: context,
    };
    let limits = limits::prepare(&mut client, &listed, &need).await?;
    print_line(format!(
        "{name} is served with {} from its next load on; `anet code --reset {name}` goes back to the site's own limits",
        described(&limits)
    ))
}

async fn reset(options: &Options, model: &str) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    let name = local_name(model);
    let mut client = connect(options).await?;
    listed_model(&mut client, &name).await?;
    let answer = client.reset_model_limits(&name).await?;
    print_line(if answer["earlier"].is_null() {
        format!("{name} had no limits of its own")
    } else {
        format!("{name} is served with the site's own limits from its next load on")
    })
}

fn described(limits: &ModelLimits) -> String {
    format!(
        "a context of {} tokens and answers of at most {}",
        limits.context_tokens, limits.max_response_tokens
    )
}

async fn listed_model(client: &mut Client, name: &str) -> Result<Value, CliError> {
    client
        .models_with_figures(|model| model["id"] == name)
        .await
        .map_err(unknown_account)?
        .into_iter()
        .find(|model| model["id"] == name)
        .ok_or_else(|| {
            CliError::Failed(format!(
                "{name} is not on this machine; `anet list` shows what is"
            ))
        })
}

/// An enterprise site knows an account only once an administrator has added
/// it (CDA-15).
fn unknown_account(error: anet_client::AnetError) -> CliError {
    if error.code() != Some("unbound_peer") {
        return error.into();
    }
    let account = ["USER", "USERNAME"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok())
        .unwrap_or_else(|| "<this account>".to_string());
    CliError::Failed(format!(
        "this site does not know the account {account}. An administrator adds it with: anet program add <name> --account {account} --as <administrator>"
    ))
}

async fn run(
    options: &Options,
    agent: &Agent,
    model: Option<&str>,
    request: &Request,
) -> Result<(), CliError> {
    let installed = agent.find().await?.ok_or_else(|| agent.missing())?;
    if installed.in_an_app {
        eprintln!(
            "anet: there is no `{}` on the PATH; taking {}",
            agent.command,
            installed.program.display()
        );
    }
    if let Some(warning) = agent.version_warning(installed.version) {
        eprintln!("anet: {warning}");
    }
    ensure_site(options).await?;
    let mut client = connect(options).await?;
    let need = Need {
        agent: agent.title,
        least_context_tokens: agent.least_context_tokens,
        asked: request.context,
    };
    let (model, wanted) = match model {
        Some(model) => named_model(&mut client, options, model, &need).await?,
        None => largest_model(&mut client, &need, agent).await?,
    };
    let name = name_of(&model)?;
    eprintln!(
        "anet: preparing {} with a context of {} tokens",
        printable(name),
        wanted.context_tokens
    );
    let folder = private_folders::own_folder(options, "agent-runs")?;
    if limits::changes_a_running_context(&model, &wanted) && run_file::another_run_lives(&folder)? {
        eprintln!(
            "anet: another `anet code` is running; if it uses {} too, the model reads its conversation again and may hold less of it",
            printable(name)
        );
    }
    let limits = limits::serve_with(&mut client, options, &model, wanted, &need).await?;
    let on_cpu = client.status().await?["load"]["device"] == "cpu";
    drop(client);

    let bridge = Bridge::open(options.socket()?, name.to_string(), agent.routes).await?;
    let url = bridge.url();
    let start = (agent.start)(&Launch {
        url: &url,
        key: bridge.key().reveal(),
        model: name,
        context_tokens: limits.context_tokens,
        max_response_tokens: limits.max_response_tokens,
        needs_a_short_prompt: on_cpu || limits.context_tokens < ROOM_FOR_EVERY_TOOL,
        arguments: &request.for_agent,
    })?;
    let contents = start
        .settings
        .as_ref()
        .map(|settings| &settings.contents[..]);
    let run_file = RunFile::write(&folder, contents)?;

    eprintln!(
        "anet: {} on {} with {}",
        agent.title,
        printable(name),
        described(&limits)
    );
    if let Some(left_out) = start.left_out {
        eprintln!("anet: {left_out}");
    }
    eprintln!(
        "anet: {} is another maker's program with its own network access; anet answers what it asks its model",
        agent.title
    );
    let mut command = std::process::Command::new(&installed.program);
    if let Some(settings) = &start.settings {
        command.arg(settings.option).arg(run_file.path());
    }
    command
        .args(&start.arguments)
        .args(&request.for_agent)
        .envs(start.variables);
    for variable in agent.not_inherited {
        command.env_remove(variable);
    }
    let ended = agent::run_to_end(command, &installed.program).await;
    drop(run_file);
    let code = ended?;
    if bridge.chat_requests() == 0 {
        eprintln!(
            "anet: {} sent no request to anet. If it did answer you, a setting managed by an organisation has sent its requests elsewhere",
            agent.title
        );
    }
    Err(CliError::Ended(code))
}

/// CDA-3: a model the site does not hold is fetched, as `anet chat` does.
async fn named_model(
    client: &mut Client,
    options: &Options,
    model: &str,
    need: &Need<'_>,
) -> Result<(Value, ModelLimits), CliError> {
    let held = client.models().await.map_err(unknown_account)?;
    let could_be_served = need.least_context_tokens..=ServeSettings::MAX_CONTEXT_TOKENS;
    if let Some(asked) = need.asked
        && !could_be_served.contains(&asked)
        && !held.iter().any(|held| held["id"] == local_name(model))
    {
        return Err(CliError::Failed(format!(
            "{} works with a context of {} to {} tokens, not {asked}; nothing was downloaded",
            need.agent,
            could_be_served.start(),
            could_be_served.end()
        )));
    }
    let name = pull::model_for_run(client, options, model).await?;
    let model = listed_model(client, &name).await?;
    if !writes_own_tool_calls(&model) {
        return Err(CliError::Failed(format!(
            "{} has no format of its own for tool calls, and {} works through tools",
            printable(&name),
            need.agent
        )));
    }
    let limits = limits::judge(client, &model, need).await?.into_limits()?;
    Ok((model, limits))
}

fn writes_own_tool_calls(model: &Value) -> bool {
    model["role"] == "explanation"
        && model["has_own_tool_format"] == true
        && !is_for_completion_only(model)
}

async fn largest_model(
    client: &mut Client,
    need: &Need<'_>,
    agent: &Agent,
) -> Result<(Value, ModelLimits), CliError> {
    let mut models = client
        .models_with_figures(writes_own_tool_calls)
        .await
        .map_err(unknown_account)?;
    models.retain(writes_own_tool_calls);
    models.sort_by_key(|model| std::cmp::Reverse(model["parameters"].as_u64()));
    let holds_the_proven = agent.proven_with.is_some_and(|proven| {
        let name = local_name(proven.catalog_name);
        models.iter().any(|model| model["id"] == name)
    });
    let mut reasons = Vec::new();
    for model in models {
        match limits::judge(client, &model, need).await? {
            Judgement::Fits(limits) => {
                eprintln!(
                    "anet: taking {}, the largest model here that {} can work with",
                    printable(name_of(&model)?),
                    need.agent
                );
                return Ok((model, limits));
            }
            Judgement::Refused(reason) => reasons.push(reason),
        }
    }
    let because = if reasons.is_empty() {
        "no chat model here has a format of its own for tool calls".to_string()
    } else {
        reasons.join("; ")
    };
    let budget = client.status().await?["budget_bytes"]
        .as_u64()
        .ok_or_else(|| CliError::Failed("the service did not state its memory".to_string()))?;
    let advice = match agent.proven_with.filter(|_| !holds_the_proven) {
        Some(proven) => advice_to_get(agent, &proven, budget),
        None => format!(
            "No other model has been recorded as doing its work yet; name one to try it, as in `anet code {} <model>`",
            agent.command
        ),
    };
    Err(CliError::Failed(format!(
        "no model on this site fits {}: {because}. {advice}",
        need.agent
    )))
}

fn advice_to_get(agent: &Agent, proven: &ProvenModel, budget: u64) -> String {
    let name = proven.catalog_name;
    if proven.engine_bytes <= budget {
        return format!(
            "{name} has been recorded as doing its work; `anet code {} {name}` downloads it and starts",
            agent.command
        );
    }
    format!(
        "{name} has been recorded as doing its work, but takes {} of memory where this site's engine has {}",
        memory_size(proven.engine_bytes),
        memory_size(budget)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(words: &[&str]) -> Result<Request, CliError> {
        let words: Vec<String> = words.iter().map(|word| word.to_string()).collect();
        Request::parse(&words)
    }

    #[test]
    fn what_follows_the_dashes_goes_to_the_agent_unchanged() {
        let request = parsed(&[
            "claude",
            "m",
            "--context",
            "49152",
            "--as",
            "ada",
            "--",
            "-p",
            "--context",
            "--",
            "x",
        ])
        .unwrap();
        assert_eq!(request.shared, ["claude", "m", "--as", "ada"]);
        assert_eq!(request.context, Some(49_152));
        assert_eq!(request.for_agent, ["-p", "--context", "--", "x"]);
        assert!(parsed(&["claude"]).unwrap().for_agent.is_empty());
    }

    #[test]
    fn a_release_starts_only_agents_a_model_has_worked_with() {
        let unproven = Agent {
            proven_with: None,
            ..claude::CLAUDE
        };
        assert!(may_start(&unproven, false).is_ok());
        let refused = may_start(&unproven, true).unwrap_err().to_string();
        assert!(refused.contains("Claude Code"), "{refused}");
        let proven = Agent {
            proven_with: Some(ProvenModel {
                catalog_name: "a:b",
                engine_bytes: 10 << 30,
            }),
            ..claude::CLAUDE
        };
        assert!(may_start(&proven, true).is_ok());
    }

    #[test]
    fn the_model_that_did_the_work_is_named_where_it_fits() {
        let proven = ProvenModel {
            catalog_name: "a:b",
            engine_bytes: 10 << 30,
        };
        let fits = advice_to_get(&claude::CLAUDE, &proven, 10 << 30);
        assert!(fits.contains("`anet code claude a:b`"), "{fits}");
        let too_large = advice_to_get(&claude::CLAUDE, &proven, 2 << 30);
        assert!(
            too_large.contains("takes 10 GB of memory") && too_large.contains("has 2 GB"),
            "{too_large}"
        );
    }

    #[test]
    fn an_option_without_its_value_is_refused() {
        for words in [
            &["--context"][..],
            &["--context", "many"],
            &["--prepare", "--"],
        ] {
            assert!(
                matches!(parsed(words), Err(CliError::Usage(_))),
                "{words:?}"
            );
        }
    }
}
