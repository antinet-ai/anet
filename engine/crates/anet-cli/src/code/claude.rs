//! Claude Code: everything it is told goes into a settings file for one
//! run, which beats the person's and the project's own (specs/0171, CDA-4,
//! CDA-16, CDA-17).

use super::agent::{Agent, Launch, SettingsFile, Start};
use super::bridge::AgentRoutes;
use crate::CliError;
use serde_json::json;

pub const CLAUDE: Agent = Agent {
    command: "claude",
    title: "Claude Code",
    installation_page: "https://code.claude.com/docs/en/setup",
    oldest_checked: [2, 1, 281],
    least_context_tokens: 32_768,
    proven_with: None,
    routes: AgentRoutes {
        chat: "/v1/messages",
        others: &["/v1/messages/count_tokens"],
    },
    // Set by a program that embeds Claude Code, it makes the settings file's
    // address and key count for nothing.
    not_inherited: &["CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST"],
    check_arguments,
    start,
};

const SETTINGS_OPTION: &str = "--settings";
const TOOLS_OPTION: &str = "--tools";
/// What reading, changing and running code takes. All of its tools and
/// their instructions fill a third of the smallest context.
const FEW_TOOLS: &str = "Bash,Read,Edit,Write,Glob,Grep";
const LEFT_OUT: &str = "its tools are Bash, Read, Edit, Write, Glob and Grep, and the others are left out to keep the prompt short; name your own with `-- --tools <names>`";
const BRIDGE_HOST: &str = "127.0.0.1";
/// A day: a long prompt takes many minutes to read on a CPU, and the site
/// ends a request that hangs.
const LONGEST_REQUEST_MILLISECONDS: u32 = 86_400_000;

fn check_arguments(arguments: &[String]) -> Result<(), CliError> {
    if names(arguments, SETTINGS_OPTION) {
        return Err(CliError::Usage(
            "anet code gives Claude Code its settings file, and a second one would take its requests elsewhere; leave out --settings".to_string(),
        ));
    }
    Ok(())
}

fn start(launch: &Launch<'_>) -> Result<Start, CliError> {
    let mut arguments = Vec::new();
    let few_tools = launch.needs_a_short_prompt && !names(launch.arguments, TOOLS_OPTION);
    if few_tools {
        arguments.extend([TOOLS_OPTION.to_string(), FEW_TOOLS.to_string()]);
    }
    arguments.extend(["--model".to_string(), launch.model.to_string()]);
    let settings = json!({ "env": environment(launch), "autoCompactEnabled": true });
    let contents = serde_json::to_vec_pretty(&settings)
        .map_err(|error| CliError::Failed(format!("the agent's settings: {error}")))?;
    Ok(Start {
        arguments,
        settings: SettingsFile {
            option: SETTINGS_OPTION,
            contents,
        },
        left_out: few_tools.then_some(LEFT_OUT),
    })
}

/// The hosts a proxy is not used for, with the bridge's among them: a proxy
/// would be sent the key and the conversation, and could not reach it.
fn hosts_without_a_proxy() -> String {
    let already = ["NO_PROXY", "no_proxy"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|hosts| !hosts.trim().is_empty());
    match already {
        Some(hosts) if hosts.trim() == "*" => hosts,
        Some(hosts) => format!("{hosts},{BRIDGE_HOST}"),
        None => BRIDGE_HOST.to_string(),
    }
}

fn environment(launch: &Launch<'_>) -> serde_json::Value {
    let hosts_without_a_proxy = hosts_without_a_proxy();
    json!({
        "NO_PROXY": hosts_without_a_proxy,
        "no_proxy": hosts_without_a_proxy,
        "ANTHROPIC_BASE_URL": launch.url,
        "ANTHROPIC_AUTH_TOKEN": launch.key,
        "ANTHROPIC_MODEL": launch.model,
        "ANTHROPIC_DEFAULT_FABLE_MODEL": launch.model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": launch.model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": launch.model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": launch.model,
        "CLAUDE_CODE_SUBAGENT_MODEL": launch.model,
        "CLAUDE_CODE_SUBAGENT_MODEL_FORCE": "1",
        // Another provider switched on in the person's shell or settings
        // would take the requests there.
        "CLAUDE_CODE_USE_BEDROCK": "0",
        "CLAUDE_CODE_USE_VERTEX": "0",
        "CLAUDE_CODE_USE_FOUNDRY": "0",
        "CLAUDE_CODE_USE_GATEWAY": "0",
        "CLAUDE_CODE_USE_MANTLE": "0",
        "CLAUDE_CODE_USE_ANTHROPIC_AWS": "0",
        "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD": "0",
        // A line that changes with every request would end the reuse of the
        // prompt's start.
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_COMPACT": "0",
        "DISABLE_AUTO_COMPACT": "0",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": launch.context_tokens.to_string(),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": launch.max_response_tokens.to_string(),
        "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": (launch.context_tokens / 8).to_string(),
        "API_TIMEOUT_MS": LONGEST_REQUEST_MILLISECONDS.to_string(),
        "API_FORCE_IDLE_TIMEOUT": "0",
        "CLAUDE_ENABLE_STREAM_WATCHDOG": "0",
        "CLAUDE_ENABLE_BYTE_WATCHDOG": "0",
    })
}

/// Whether the arguments give `option`, as `--option value` or
/// `--option=value`.
fn names(arguments: &[String], option: &str) -> bool {
    arguments
        .iter()
        .take_while(|argument| *argument != "--")
        .any(|argument| {
            argument
                .strip_prefix(option)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn started(needs_a_short_prompt: bool, arguments: &[&str]) -> Start {
        let arguments: Vec<String> = arguments.iter().map(|word| word.to_string()).collect();
        start(&Launch {
            url: "http://127.0.0.1:4711",
            key: "the key",
            model: "m",
            context_tokens: 32_768,
            max_response_tokens: 4096,
            needs_a_short_prompt,
            arguments: &arguments,
        })
        .unwrap()
    }

    #[test]
    fn the_key_and_the_limits_are_in_the_settings_and_not_in_the_arguments() {
        let start = started(false, &["-p", "Fix it"]);
        assert_eq!(start.arguments, ["--model", "m"]);
        let settings: serde_json::Value = serde_json::from_slice(&start.settings.contents).unwrap();
        let environment = settings["env"].as_object().unwrap();
        assert!(environment.values().all(serde_json::Value::is_string));
        for (name, value) in [
            ("ANTHROPIC_BASE_URL", "http://127.0.0.1:4711"),
            ("ANTHROPIC_AUTH_TOKEN", "the key"),
            ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "32768"),
            ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "4096"),
            ("CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS", "4096"),
        ] {
            assert_eq!(environment[name], value);
        }
        for name in ["NO_PROXY", "no_proxy"] {
            assert!(environment[name].as_str().unwrap().contains("127.0.0.1"));
        }
    }

    #[test]
    fn the_person_chooses_the_tools_and_not_the_settings_file() {
        let start = started(true, &["-p", "Fix it"]);
        assert_eq!(start.arguments[..2], ["--tools", FEW_TOOLS]);
        assert!(start.left_out.is_some());
        for own in [&["--tools", "Read"][..], &["--tools=Read"]] {
            assert_eq!(started(true, own).arguments, ["--model", "m"]);
        }
        let given = |words: &[&str]| {
            let words: Vec<String> = words.iter().map(|word| word.to_string()).collect();
            check_arguments(&words)
        };
        assert!(given(&["--settings", "x"]).is_err());
        assert!(given(&["--settings=x"]).is_err());
        assert!(given(&["-p", "--", "--settings"]).is_ok());
    }
}
