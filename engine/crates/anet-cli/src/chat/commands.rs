//! Every `anet` command typed in the prompt (specs/0153, TCH-21 to TCH-24),
//! and which model a message goes to when none was named (TCH-20).

use super::interrupts::Interrupts;
use crate::service_control::ensure_site;
use crate::{CliError, Options};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// The roles a model answers a conversation in.
const CHAT_ROLES: [&str; 2] = ["explanation", "micro-chat"];

/// How long a command has after Ctrl-C to end by itself before it is ended.
const STOP_GRACE: Duration = Duration::from_secs(2);
const EXIT_POLL: Duration = Duration::from_millis(50);

/// A command line split as a shell splits one: blanks separate words,
/// single quotes keep everything, double quotes keep blanks, and a
/// backslash takes the next character as it is.
pub fn split_command_line(text: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        match character {
            '\'' => {
                in_word = true;
                loop {
                    match characters.next() {
                        Some('\'') => break,
                        Some(kept) => word.push(kept),
                        None => return Err("a single quote is not closed".to_string()),
                    }
                }
            }
            '"' => {
                in_word = true;
                loop {
                    match characters.next() {
                        Some('"') => break,
                        Some('\\') => match characters.next() {
                            Some(kept) => word.push(kept),
                            None => return Err("a double quote is not closed".to_string()),
                        },
                        Some(kept) => word.push(kept),
                        None => return Err("a double quote is not closed".to_string()),
                    }
                }
            }
            '\\' => {
                in_word = true;
                match characters.next() {
                    Some(kept) => word.push(kept),
                    None => return Err("the line ends in a backslash".to_string()),
                }
            }
            blank if blank.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut word));
                    in_word = false;
                }
            }
            other => {
                in_word = true;
                word.push(other);
            }
        }
    }
    if in_word {
        words.push(word);
    }
    Ok(words)
}

/// Runs `anet <arguments>` with the terminal handed to it, so it shows its
/// own progress, asks its own password and says its own errors, and waits
/// for it. Ctrl-C reaches the command from the terminal itself; one that has
/// not ended `STOP_GRACE` later is ended.
pub async fn run_anet_command(
    arguments: &[String],
    options: &Options,
    interrupts: &mut Interrupts,
) -> Result<(), CliError> {
    let executable = std::env::current_exe().map_err(|source| CliError::Io {
        action: "find",
        path: PathBuf::from("the anet executable"),
        source,
    })?;
    let mut command = std::process::Command::new(&executable);
    command.args(arguments);
    // The command works on the same site and service as this prompt.
    if let Some(socket) = &options.socket {
        command.env("ANET_SOCKET", socket);
    }
    if let Some(home) = &options.home {
        command.env(crate::site_home::HOME_VARIABLE, home);
    }
    let mut child = command.spawn().map_err(|source| CliError::Io {
        action: "start",
        path: executable.clone(),
        source,
    })?;
    let mut end_by = None;
    loop {
        if child
            .try_wait()
            .map_err(|source| CliError::Io {
                action: "wait for",
                path: executable.clone(),
                source,
            })?
            .is_some()
        {
            break;
        }
        if end_by.is_some_and(|deadline| Instant::now() >= deadline) {
            child.kill().map_err(|source| CliError::Io {
                action: "stop",
                path: executable.clone(),
                source,
            })?;
        }
        tokio::select! {
            biased;
            interrupted = interrupts.next() => {
                interrupted.map_err(super::terminal_error("listen for Ctrl-C on"))?;
                end_by.get_or_insert(Instant::now() + STOP_GRACE);
            }
            () = tokio::time::sleep(EXIT_POLL) => {}
        }
    }
    interrupts
        .forget_pending()
        .await
        .map_err(super::terminal_error("listen for Ctrl-C on"))
}

/// `/serve` with no options: the personal site's service is started if it
/// is not running, and where it answers is said once it does (TCH-24).
pub async fn serve_in_background(options: &Options) -> Result<String, CliError> {
    ensure_site(options).await?;
    let socket = options.socket()?;
    let mut client = antinet::Client::connect(&antinet::ConnectOptions {
        socket: Some(socket.clone()),
        ..antinet::ConnectOptions::default()
    })
    .await
    .map_err(|error| {
        CliError::Failed(format!(
            "no service answers on {} ({error}); a site's system service starts with `anet service install`",
            socket.display()
        ))
    })?;
    let mut said = format!("The service answers on {}", socket.display());
    if options.personal_home()?.is_some() {
        let status = client.status().await?;
        match crate::models::apps_line(&status) {
            Some(apps) if status["apps"]["open"] == true => {
                said.push_str(&format!(", and apps reach it at {apps}"));
            }
            Some(apps) => said.push_str(&format!(", but {apps}")),
            None => {}
        }
    }
    said.push('.');
    Ok(said)
}

/// Which model a message goes to when none was named (TCH-20).
#[derive(Debug, PartialEq, Eq)]
pub enum ModelChoice {
    Chosen(String),
    /// Several chat models and none loaded: the person names one.
    Several(Vec<String>),
    /// No chat model in the store.
    None,
}

/// The loaded chat model the service used last, else the only chat model
/// in the store. `status` is `/v1/status`, `models` the `/v1/models` list.
pub fn choose_model(status: &serde_json::Value, models: &[serde_json::Value]) -> ModelChoice {
    let chat_models = chat_model_names(models);
    let empty = Vec::new();
    let loaded = status["loaded"].as_array().unwrap_or(&empty);
    let last_used = loaded
        .iter()
        .filter_map(|model| {
            let name = model["name"].as_str()?;
            let idle = model["idle_seconds"].as_u64()?;
            chat_models
                .iter()
                .any(|chat| chat == name)
                .then_some((idle, name))
        })
        .min_by_key(|(idle, _)| *idle);
    if let Some((_, name)) = last_used {
        return ModelChoice::Chosen(name.to_string());
    }
    match chat_models.as_slice() {
        [] => ModelChoice::None,
        [only] => ModelChoice::Chosen(only.clone()),
        _ => ModelChoice::Several(chat_models),
    }
}

/// Whether a listed model has no chat template or is offered for completing
/// text alone (specs/0172, FIM-24).
pub fn is_for_completion_only(model: &serde_json::Value) -> bool {
    model["text_completion"]["completion_only"] == true
}

/// The names of the store's models that hold a conversation.
pub fn chat_model_names(models: &[serde_json::Value]) -> Vec<String> {
    models
        .iter()
        .filter(|model| {
            model["role"]
                .as_str()
                .is_some_and(|role| CHAT_ROLES.contains(&role))
                && !is_for_completion_only(model)
        })
        .filter_map(|model| model["id"].as_str().map(str::to_string))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn words(text: &str) -> Vec<String> {
        split_command_line(text).unwrap()
    }

    #[test]
    fn a_command_line_is_split_as_a_shell_splits_it() {
        assert_eq!(words("pull qwen3:4b"), ["pull", "qwen3:4b"]);
        assert_eq!(
            words(r#"import '/Volumes/My Models/a.gguf' --name "my model" --version 1"#),
            [
                "import",
                "/Volumes/My Models/a.gguf",
                "--name",
                "my model",
                "--version",
                "1"
            ]
        );
        assert_eq!(words(r"import My\ Model.gguf"), ["import", "My Model.gguf"]);
        assert_eq!(
            words(r#"rerank "say \"hi\"" ''"#),
            ["rerank", r#"say "hi""#, ""]
        );
        assert_eq!(words("   "), Vec::<String>::new());
        assert!(split_command_line("pull 'open").is_err());
        assert!(split_command_line("pull \"open").is_err());
        assert!(split_command_line("pull trailing\\").is_err());
    }

    fn models() -> Vec<serde_json::Value> {
        vec![
            json!({"id": "qwen3-4b", "role": "explanation"}),
            json!({"id": "bge", "role": "embedding"}),
            json!({"id": "qwen3-0.6b", "role": "explanation"}),
            json!({"id": "codon", "role": "micro-chat"}),
            json!({"id": "coder", "role": "explanation", "text_completion": {"completion_only": true}}),
        ]
    }

    #[test]
    fn the_loaded_chat_model_used_last_is_chosen() {
        let status = json!({"loaded": [
            {"name": "bge", "idle_seconds": 1},
            {"name": "qwen3-4b", "idle_seconds": 300},
            {"name": "qwen3-0.6b", "idle_seconds": 20},
        ]});
        assert_eq!(
            choose_model(&status, &models()),
            ModelChoice::Chosen("qwen3-0.6b".to_string())
        );
    }

    #[test]
    fn with_nothing_loaded_the_only_chat_model_is_chosen_and_several_are_listed() {
        let idle = json!({"loaded": []});
        assert_eq!(
            choose_model(&idle, &[json!({"id": "qwen3-4b", "role": "explanation"})]),
            ModelChoice::Chosen("qwen3-4b".to_string())
        );
        assert_eq!(
            choose_model(&idle, &models()),
            ModelChoice::Several(vec![
                "qwen3-4b".to_string(),
                "qwen3-0.6b".to_string(),
                "codon".to_string()
            ])
        );
        assert_eq!(
            choose_model(&idle, &[json!({"id": "bge", "role": "embedding"})]),
            ModelChoice::None
        );
        let coder = &models()[4..];
        let loaded = json!({"loaded": [{"name": "coder", "idle_seconds": 0}]});
        assert_eq!(choose_model(&idle, coder), ModelChoice::None);
        assert_eq!(choose_model(&loaded, coder), ModelChoice::None);
        assert_eq!(choose_model(&json!({}), &[]), ModelChoice::None);
    }
}
