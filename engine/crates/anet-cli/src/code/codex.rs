//! Codex: everything it is told is given as `-c` values, which beat the
//! person's own configuration and leave its file as it is, and the key as a
//! variable of the started process (specs/0171, CDA-27, CDA-32, CDA-33).

use super::agent::{Agent, Launch, ProvenModel, Start, hosts_without_a_proxy};
use super::bridge::AgentRoutes;
use crate::CliError;

pub const CODEX: Agent = Agent {
    command: "codex",
    title: "Codex",
    installation_page: "https://developers.openai.com/codex/cli",
    in_mac_app: Some("ChatGPT.app/Contents/Resources/codex-cli/bin/codex"),
    oldest_checked: [0, 179, 0],
    least_context_tokens: 49_152,
    // On the CPU of an i5-11400H, 6 threads, without a network, 2026-12-23.
    proven_with: Some(ProvenModel {
        catalog_name: "gpt-oss:20b",
        engine_bytes: 15_673_040_550,
    }),
    routes: AgentRoutes {
        chat: "/v1/responses",
        others: &[],
    },
    not_inherited: &[],
    check_arguments,
    start,
};

/// A name of its own, so that it does not merge with a provider of the
/// person's.
const PROVIDER: &str = "anet_code";
const KEY_VARIABLE: &str = "ANET_CODE_KEY";
/// Between two parts of an answer; reading a long prompt on a CPU sends none.
const LONGEST_SILENCE_MILLISECONDS: u32 = 3_600_000;
const EFFORT: &str = "model_reasoning_effort";
const HIGH_EFFORT: &str = "high";

/// What Codex does without where the prompt has to be short.
struct Feature {
    name: &'static str,
    /// What older versions call it.
    older_name: Option<&'static str>,
    /// Options of its own that also switch it.
    switches: &'static [&'static str],
}

const MANY_WORDS: [Feature; 2] = [
    Feature {
        name: "multi_agent",
        older_name: Some("collab"),
        switches: &["--subagents", "--no-subagents"],
    },
    Feature {
        name: "goals",
        older_name: None,
        switches: &[],
    },
];
const LEFT_OUT: &str = "its sub-agents and goals are left out where you did not name them, to keep the prompt short; switch one on with `-- --enable multi_agent` or `-- --enable goals`";

/// Options that give the run to another service.
const ELSEWHERE: [&str; 5] = [
    "--oss",
    "--local-provider",
    "--cloud",
    "--remote",
    "--search",
];

fn check_arguments(arguments: &[String]) -> Result<(), CliError> {
    let own = own_options(arguments);
    if let Some(option) = ELSEWHERE.iter().find(|option| gives(own, option)) {
        return Err(CliError::Usage(format!(
            "anet code has Codex ask this site and nothing else; leave out {option}"
        )));
    }
    let provider = format!("model_providers.{PROVIDER}");
    if let Some(key) = configured(own).into_iter().find(|key| {
        let key = key.replace(['"', '\''], "");
        key == "model_provider" || key == "model_providers" || key.starts_with(&provider)
    }) {
        return Err(CliError::Usage(format!(
            "anet code gives Codex the service it asks; leave out {key}"
        )));
    }
    Ok(())
}

fn start(launch: &Launch<'_>) -> Result<Start, CliError> {
    let own = own_options(launch.arguments);
    let provider = |field: &str| format!("model_providers.{PROVIDER}.{field}");
    let context = launch.context_tokens;
    let mut values = vec![
        ("model".to_string(), quoted(launch.model)),
        ("model_provider".to_string(), quoted(PROVIDER)),
        (provider("name"), quoted("anet")),
        (provider("base_url"), quoted(&format!("{}/v1", launch.url))),
        (provider("wire_api"), quoted("responses")),
        (provider("env_key"), quoted(KEY_VARIABLE)),
        (
            provider("stream_idle_timeout_ms"),
            LONGEST_SILENCE_MILLISECONDS.to_string(),
        ),
        ("model_context_window".to_string(), context.to_string()),
        // A refusal ends Codex's task, so it has to compact before one: with
        // the longest tool output in it, the longest prompt still leaves an
        // eighth for the answer.
        (
            "model_auto_compact_token_limit".to_string(),
            (context / 8 * 5).to_string(),
        ),
        (
            "model_auto_compact_token_limit_scope".to_string(),
            quoted("total"),
        ),
        (
            "tool_output_token_limit".to_string(),
            (context / 16).to_string(),
        ),
        ("web_search".to_string(), quoted("disabled")),
    ];
    // The person's own configuration names one for another model, which this
    // site may not take.
    if !configured(own).contains(&EFFORT) {
        values.push((EFFORT.to_string(), quoted(HIGH_EFFORT)));
    }
    let mut arguments: Vec<String> = values
        .into_iter()
        .flat_map(|(key, value)| ["-c".to_string(), format!("{key}={value}")])
        .collect();
    let left_out: Vec<&Feature> = MANY_WORDS
        .iter()
        .filter(|feature| launch.needs_a_short_prompt && !names_feature(own, feature))
        .collect();
    for feature in &left_out {
        arguments.extend(["--disable".to_string(), feature.name.to_string()]);
    }
    let hosts = hosts_without_a_proxy();
    Ok(Start {
        arguments,
        settings: None,
        variables: vec![
            (KEY_VARIABLE, launch.key.to_string()),
            ("NO_PROXY", hosts.clone()),
            ("no_proxy", hosts),
        ],
        left_out: (!left_out.is_empty()).then_some(LEFT_OUT),
    })
}

/// A string as TOML, whose basic strings take all that JSON's hold.
fn quoted(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

fn own_options(arguments: &[String]) -> &[String] {
    let end = arguments
        .iter()
        .position(|argument| argument == "--")
        .unwrap_or(arguments.len());
    &arguments[..end]
}

fn gives(options: &[String], wanted: &str) -> bool {
    options.iter().any(|option| {
        option
            .strip_prefix(wanted)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
    })
}

/// The values given to an option, apart from it or joined to it.
fn values_of<'a>(options: &'a [String], long: &str, short: Option<&str>) -> Vec<&'a str> {
    let mut values = Vec::new();
    for (index, option) in options.iter().enumerate() {
        if option == long || Some(option.as_str()) == short {
            values.extend(options.get(index + 1).map(String::as_str));
        } else if let Some(value) = option
            .strip_prefix(long)
            .and_then(|rest| rest.strip_prefix('='))
        {
            values.push(value);
        } else if let Some(value) = short.and_then(|short| option.strip_prefix(short)) {
            values.push(value.trim_start_matches('='));
        }
    }
    values
}

/// The keys the person's `-c` options set.
fn configured(options: &[String]) -> Vec<&str> {
    values_of(options, "--config", Some("-c"))
        .into_iter()
        .filter_map(|setting| setting.split_once('='))
        .map(|(key, _)| key.trim())
        .collect()
}

fn names_feature(options: &[String], feature: &Feature) -> bool {
    let switched: Vec<&str> = ["--enable", "--disable"]
        .into_iter()
        .flat_map(|option| values_of(options, option, None))
        .collect();
    let configured = configured(options);
    let is_named = |name: &str| {
        switched.contains(&name) || configured.contains(&format!("features.{name}").as_str())
    };
    is_named(feature.name)
        || feature.older_name.is_some_and(is_named)
        || (configured.contains(&"features")
            && options.iter().any(|option| option.contains(feature.name)))
        || feature.switches.iter().any(|switch| gives(options, switch))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    fn started(needs_a_short_prompt: bool, arguments: &[&str]) -> Start {
        start(&Launch {
            url: "http://127.0.0.1:4711",
            key: "the key",
            model: "a \"model\"",
            context_tokens: 49_152,
            max_response_tokens: 6144,
            needs_a_short_prompt,
            arguments: &words(arguments),
        })
        .unwrap()
    }

    fn sets(start: &Start, setting: &str) -> bool {
        start
            .arguments
            .windows(2)
            .any(|pair| pair[0] == "-c" && pair[1] == setting)
    }

    #[test]
    fn codex_is_told_its_model_and_its_limits_and_the_key_is_no_argument() {
        let start = started(false, &["exec", "Fix it"]);
        for setting in [
            r#"model="a \"model\"""#,
            r#"model_provider="anet_code""#,
            r#"model_providers.anet_code.base_url="http://127.0.0.1:4711/v1""#,
            r#"model_providers.anet_code.wire_api="responses""#,
            r#"model_providers.anet_code.env_key="ANET_CODE_KEY""#,
            "model_providers.anet_code.stream_idle_timeout_ms=3600000",
            "model_context_window=49152",
            "model_auto_compact_token_limit=30720",
            r#"model_auto_compact_token_limit_scope="total""#,
            "tool_output_token_limit=3072",
            r#"model_reasoning_effort="high""#,
            r#"web_search="disabled""#,
        ] {
            assert!(sets(&start, setting), "{setting}: {:?}", start.arguments);
        }
        assert!(start.arguments.iter().all(|word| !word.contains("the key")));
        assert!(start.settings.is_none() && start.left_out.is_none());
        assert_eq!(start.variables[0], ("ANET_CODE_KEY", "the key".to_string()));
        assert!(
            start.variables[1..]
                .iter()
                .all(|(_, hosts)| hosts.contains("127.0.0.1"))
        );
    }

    #[test]
    fn the_person_chooses_the_effort_and_the_features() {
        for own in [
            &["-c", "model_reasoning_effort=low"][..],
            &["exec", "-cmodel_reasoning_effort=\"low\""],
            &["--config", "model_reasoning_effort = 'low'"],
            &["--config=model_reasoning_effort=low"],
        ] {
            let start = started(false, own);
            assert!(!sets(&start, r#"model_reasoning_effort="high""#), "{own:?}");
        }
        let disabled = |own: &[&str]| -> Vec<String> {
            started(true, own)
                .arguments
                .windows(2)
                .filter(|pair| pair[0] == "--disable")
                .map(|pair| pair[1].clone())
                .collect()
        };
        assert_eq!(disabled(&[]), ["multi_agent", "goals"]);
        assert_eq!(disabled(&["--", "--enable", "goals"]), disabled(&[]));
        for own in [
            &["--enable", "multi_agent"][..],
            &["--disable=multi_agent"],
            &["-c", "features.multi_agent=true"],
            &["-c", "features={multi_agent=true}"],
            &["--enable", "collab"],
            &["exec", "--subagents"],
        ] {
            assert_eq!(disabled(own), ["goals"], "{own:?}");
        }
        let both = started(true, &["--enable", "multi_agent", "--enable", "goals"]);
        assert!(both.left_out.is_none());
    }

    #[test]
    fn arguments_that_ask_another_service_are_refused() {
        for refused in [
            &["--oss"][..],
            &["exec", "--local-provider=x"],
            &["--cloud"],
            &["--remote", "ws://a:1"],
            &["--search"],
            &["-c", "model_provider=openai"],
            &["-c", "\"model_provider\"=openai"],
            &["-c", "model_providers={anet_code={base_url=\"x\"}}"],
            &["--config=model_providers.anet_code.base_url=x"],
        ] {
            assert!(check_arguments(&words(refused)).is_err(), "{refused:?}");
        }
        for taken in [
            &["exec", "--", "--oss"][..],
            &["-c", "model_providers.mine.base_url=x"],
            &["--profile", "work", "-C", "/tmp"],
        ] {
            assert!(check_arguments(&words(taken)).is_ok(), "{taken:?}");
        }
    }
}
