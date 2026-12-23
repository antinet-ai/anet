//! `anet editor` (specs/0172, FIM-36, FIM-38, FIM-41): opens and closes the
//! address of this machine that editors are given.

use crate::output::print_line;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect as connect_to_service};
use serde_json::Value;

pub async fn editor(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if !options.positional.is_empty() {
        return Err(CliError::Usage("anet editor takes no name".to_string()));
    }
    if options.off && (options.port.is_some() || options.new_key) {
        return Err(CliError::Usage(
            "--off closes the address and forgets its key, so it goes with neither --port nor --new-key"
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
    let opened = service
        .open_editor_address(options.port, options.new_key)
        .await?;
    print_line(opened_text(&opened)?)
}

fn opened_text(opened: &Value) -> Result<String, CliError> {
    let base_url = opened["base_url"].as_str().ok_or_else(|| {
        CliError::Failed("the service did not say where the address for editors is".to_string())
    })?;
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
         It lists this site's models and does not complete code yet.\n\
         It answers while the anet service runs. After the computer restarts, any command that\n\
         uses the service, such as `anet list`, starts it. `anet editor --off` closes the address."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_key_is_shown_when_it_is_made_and_named_otherwise() {
        let base_url = "http://127.0.0.1:11435";
        let made = opened_text(&json!({ "base_url": base_url, "key": "abc123" })).unwrap();
        assert!(made.contains("key       abc123\n"), "{made}");
        let kept = opened_text(&json!({ "base_url": base_url })).unwrap();
        assert!(kept.contains("`anet editor --new-key` makes another"));
        for text in [made, kept] {
            assert!(text.contains(base_url), "{text}");
            assert!(text.contains("does not complete code yet"), "{text}");
        }
        assert!(opened_text(&json!({})).is_err());
    }
}
