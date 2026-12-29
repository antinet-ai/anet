//! `anet editor` (specs/0172, FIM-36 to FIM-38, FIM-41): opens and closes
//! the address of this machine that editors are given, and says what to
//! enter in them.

use crate::editor_settings::{EditorModel, settings};
use crate::output::print_line;
use crate::screen::printable;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect as connect_to_service, local_name};
use anet_catalog::Catalog;
use serde_json::Value;

const NO_KEY_AT_HAND: &str = "<the key>";

pub async fn editor(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let asked_for = match options.positional.as_slice() {
        [] => None,
        [name] => Some(local_name(name)),
        _ => {
            return Err(CliError::Usage(
                "anet editor takes one model's name at most".to_string(),
            ));
        }
    };
    if options.off && (options.port.is_some() || options.new_key || asked_for.is_some()) {
        return Err(CliError::Usage(
            "--off closes the address and forgets its key, so it goes with no model, --port or --new-key"
                .to_string(),
        ));
    }
    ensure_own_service(&options).await?;
    let mut service = connect_to_service(&options).await?;
    if options.off {
        let was_open = service.close_editor_address().await?;
        return print_line(if was_open {
            "closed the address for editors; its key no longer works"
        } else {
            "the address for editors was not open"
        });
    }
    let models = service
        .models_with_figures(|model| model["text_completion"]["infill_format"].is_string())
        .await?;
    let model = choose_model(&models, asked_for.as_deref())?;
    let opened = service
        .open_editor_address(options.port, options.new_key)
        .await?;
    print_line(opened_text(&opened, &model)?)
}

enum ModelChoice {
    Chosen(EditorModel),
    /// The person names one of these.
    Several(Vec<String>),
    None,
}

/// The model named, or the one that is for completing code, or the only one
/// that can.
fn choose_model(models: &[Value], asked_for: Option<&str>) -> Result<ModelChoice, CliError> {
    if let Some(name) = asked_for {
        let model = models
            .iter()
            .find(|model| model["id"] == name)
            .ok_or_else(|| {
                CliError::Failed(format!(
                    "{} is not on this machine; `anet list` shows what is",
                    printable(name)
                ))
            })?;
        return EditorModel::of(model, name_for_editors(name)?)
            .map(ModelChoice::Chosen)
            .ok_or_else(|| {
                let reason = model["text_completion"]["cannot_fill_in"]
                    .as_str()
                    .unwrap_or("it completes no text here");
                CliError::Failed(format!(
                    "{} cannot fill in code between two parts of a file: {}",
                    printable(name),
                    printable(reason)
                ))
            });
    }
    let fill_in: Vec<&Value> = models
        .iter()
        .filter(|model| model["text_completion"]["infill_format"].is_string())
        .collect();
    let for_code_alone: Vec<&Value> = fill_in
        .iter()
        .copied()
        .filter(|model| model["text_completion"]["completion_only"] == true)
        .collect();
    let candidates = if for_code_alone.is_empty() {
        fill_in
    } else {
        for_code_alone
    };
    let names: Vec<&str> = candidates
        .iter()
        .filter_map(|model| model["id"].as_str())
        .collect();
    match names.as_slice() {
        [] => Ok(ModelChoice::None),
        [only] => choose_model(models, Some(only)),
        _ => Ok(ModelChoice::Several(
            names.into_iter().map(str::to_string).collect(),
        )),
    }
}

/// With its colon for a model of the catalog, since editors tell the family
/// by the part before it (FIM-19).
fn name_for_editors(stored: &str) -> Result<String, CliError> {
    let catalog = Catalog::embedded()?;
    Ok(catalog
        .entries()
        .iter()
        .find(|entry| entry.store_name() == stored)
        .map_or_else(
            || stored.to_string(),
            |entry| format!("{}:{}", entry.name, entry.tag),
        ))
}

fn opened_text(opened: &Value, model: &ModelChoice) -> Result<String, CliError> {
    let base_url = opened["base_url"].as_str().ok_or_else(|| {
        CliError::Failed("the service did not say where the address for editors is".to_string())
    })?;
    let port = opened["port"].as_u64().ok_or_else(|| {
        CliError::Failed("the service did not say which port editors use".to_string())
    })?;
    let what_to_enter = match model {
        ModelChoice::Chosen(model) => format!(
            "\n\nWhat to enter in the editor you use:\n\n{}",
            settings(
                model,
                base_url,
                port,
                opened["key"].as_str().unwrap_or(NO_KEY_AT_HAND)
            )
        ),
        ModelChoice::Several(names) => format!(
            "\n\nSeveral models here complete code. `anet editor <model>` prints what to enter in your\neditor for one of them: {}",
            printable(&names.join(", "))
        ),
        ModelChoice::None => "\n\nNo model here was trained to fill in code between two parts of a file, so there is\nnothing to enter in an editor yet.".to_string(),
    };
    let key = match opened["key"].as_str() {
        Some(key) => format!(
            "{key}\nThis key is shown once. `anet editor --new-key` makes another and ends this one."
        ),
        None => "the one shown when it was made; `anet editor --new-key` makes another".to_string(),
    };
    let who = if cfg!(target_os = "macos") {
        "Any account of this computer that has the key is answered, so keep it to yourself."
    } else {
        "It answers programs of your own account that have the key."
    };
    Ok(format!(
        "The address for editors is open, on this machine only.\n  \
         base URL  {base_url}\n  \
         key       {key}\n\
         {who}\n\
         It lists this site's models and completes code with them.\n\
         It answers while the anet service runs. After the computer restarts, any command that\n\
         uses the service, such as `anet list`, starts it. `anet editor --off` closes the address.{what_to_enter}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_key_is_shown_when_it_is_made_and_named_otherwise() {
        let base_url = "http://127.0.0.1:11435";
        let none = ModelChoice::None;
        let opened = json!({ "base_url": base_url, "port": 11435, "key": "abc123" });
        let made = opened_text(&opened, &none).unwrap();
        assert!(made.contains("key       abc123\n"), "{made}");
        let kept = json!({ "base_url": base_url, "port": 11435 });
        let kept = opened_text(&kept, &none).unwrap();
        assert!(kept.contains("`anet editor --new-key` makes another"));
        for text in [made, kept] {
            assert!(text.contains(base_url), "{text}");
            assert!(text.contains("nothing to enter"), "{text}");
        }
        assert!(opened_text(&json!({}), &none).is_err());
    }

    fn listed(name: &str, format: Option<&str>, completion_only: bool) -> Value {
        json!({ "id": name, "text_completion": {
            "infill_format": format, "completion_only": completion_only
        }})
    }

    fn chosen(models: &[Value], asked_for: Option<&str>) -> Result<String, String> {
        let opened = json!({ "base_url": "http://127.0.0.1:1", "port": 1, "key": "abc123" });
        choose_model(models, asked_for)
            .and_then(|choice| opened_text(&opened, &choice))
            .map_err(|error| error.to_string())
    }

    #[test]
    fn the_settings_are_for_the_model_named_or_the_one_that_completes_code() {
        let chat = listed("chat", None, false);
        let both = listed("qwen3-coder-30b", Some("qwen-coder"), false);
        let code = listed("my-coder", Some("qwen-coder"), true);
        let one = chosen(&[chat.clone(), code.clone()], None).unwrap();
        assert!(one.contains("model_name = \"my-coder\""), "{one}");
        assert!(one.contains("api_key = \"abc123\""), "{one}");
        let all = [chat, both, code];
        let preferred = chosen(&all, None).unwrap();
        assert!(preferred.contains("model_name = \"my-coder\""));
        let named = chosen(&all, Some("qwen3-coder-30b")).unwrap();
        assert!(named.contains("model_name = \"qwen3-coder-30b\""));
        let several = [
            listed("a", Some("qwen-coder"), true),
            listed("b", Some("qwen-coder"), true),
        ];
        assert!(chosen(&several, None).unwrap().contains("a, b"));
        assert!(chosen(&all, Some("chat")).unwrap_err().contains("fill in"));
        assert!(
            chosen(&all, Some("absent"))
                .unwrap_err()
                .contains("anet list")
        );
    }
}
