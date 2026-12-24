//! What a person enters in each code editor to have a model of this site
//! complete their code (specs/0172, FIM-37). The names of the settings were
//! read in each editor's source, at the commits the spec lists.

use serde_json::Value;

/// A completion is a line or a few. Editors that ask for thousands of
/// tokens rely on closing the connection, which costs the time until then.
const ANSWER_TOKENS: u64 = 128;
/// What Continue takes around the cursor unless told otherwise.
const CONTINUE_PROMPT_TOKENS: u64 = 1024;
/// Continue drops an answer after two and a half times this, and its own
/// 150 ms is shorter than most computers need for a line.
const CONTINUE_PATIENCE_MILLISECONDS: u32 = 1000;
/// minuet cuts its text by characters, so in a longer file the start of the
/// prompt moves with each key and all of it is read again.
const MINUET_WINDOW_CHARACTERS: u32 = 2000;
/// In this mode the plugin counts characters where it otherwise counts
/// lines, and its own 256 and 64 are a few lines of code.
const LLAMA_VSCODE_CHARACTERS: (u32, u32) = (1500, 500);

/// How the editors that write a model's marks themselves are told which.
struct Marks {
    /// The words Continue finds the family by in a model's name.
    named_by: &'static [&'static str],
    zed: &'static str,
    twinny: &'static str,
    prefix: &'static str,
    suffix: &'static str,
    middle: &'static str,
}

const BARS: Marks = Marks {
    named_by: &["qwen", "coder"],
    zed: "qwen",
    twinny: "codeqwen",
    prefix: "<|fim_prefix|>",
    suffix: "<|fim_suffix|>",
    middle: "<|fim_middle|>",
};

const ANGLES: Marks = Marks {
    named_by: &["starcoder"],
    zed: "star_coder",
    twinny: "starcoder",
    prefix: "<fim_prefix>",
    suffix: "<fim_suffix>",
    middle: "<fim_middle>",
};

fn marks_of(format: &str) -> Option<Marks> {
    Some(match format {
        "qwen-coder" => BARS,
        "granite-4" => Marks {
            named_by: &["granite", "4"],
            ..BARS
        },
        "codegemma" => Marks {
            named_by: &["codegemma"],
            zed: "code_gemma",
            twinny: "codegemma",
            ..BARS
        },
        "starcoder2" => ANGLES,
        // Editors take this family for one that is asked in a chat.
        "granite-3.3" => Marks {
            named_by: &["starcoder"],
            ..ANGLES
        },
        "deepseek-coder" => Marks {
            named_by: &["deepseek"],
            zed: "deepseek_coder",
            twinny: "deepseek",
            prefix: "<\u{ff5c}fim\u{2581}begin\u{ff5c}>",
            suffix: "<\u{ff5c}fim\u{2581}hole\u{ff5c}>",
            middle: "<\u{ff5c}fim\u{2581}end\u{ff5c}>",
        },
        "code-llama" => Marks {
            named_by: &["codellama"],
            zed: "code_llama",
            twinny: "codellama",
            prefix: "<PRE> ",
            suffix: " <SUF>",
            middle: " <MID>",
        },
        _ => return None,
    })
}

/// A model an editor can be given.
pub struct EditorModel {
    /// With the colon where the catalog has one, which editors read the
    /// family from.
    name: String,
    marks: Marks,
    context_tokens: Option<u64>,
}

impl EditorModel {
    /// Of an entry of `/v1/models`; `None` for one that cannot fill in.
    pub fn of(model: &Value, name: String) -> Option<Self> {
        let format = model["text_completion"]["infill_format"].as_str()?;
        Some(Self {
            name,
            marks: marks_of(format)?,
            context_tokens: model["limits"]["context_tokens"].as_u64(),
        })
    }

    fn name_shows_its_family(&self) -> bool {
        let name = self.name.to_lowercase();
        self.marks.named_by.iter().all(|word| name.contains(word))
    }
}

/// The settings of every editor, one after another.
pub fn settings(model: &EditorModel, base_url: &str, port: u64, key: &str) -> String {
    [
        (
            "Continue, in ~/.continue/config.yaml",
            in_continue(model, base_url, key),
        ),
        ("Zed, in settings.json", in_zed(model, base_url, key)),
        (
            "Tabby, in ~/.tabby/config.toml",
            in_tabby(model, base_url, key),
        ),
        ("Twinny, as a new provider", in_twinny(model, port, key)),
        (
            "minuet, in Neovim's configuration",
            in_minuet(model, base_url, key),
        ),
        (
            "llama.vscode, in settings.json",
            in_llama_vscode(model, base_url, key),
        ),
    ]
    .map(|(editor, lines)| format!("{editor}\n\n{}", indented(&lines)))
    .join("\n\n")
}

fn indented(lines: &str) -> String {
    lines
        .lines()
        .map(|line| format!("    {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn in_continue(model: &EditorModel, base_url: &str, key: &str) -> String {
    let EditorModel { name, marks, .. } = model;
    let window = model
        .context_tokens
        .map_or(CONTINUE_PROMPT_TOKENS, |context| {
            CONTINUE_PROMPT_TOKENS.min(context.saturating_sub(ANSWER_TOKENS))
        });
    let template = if model.name_shows_its_family() {
        String::new()
    } else {
        format!(
            "\n    promptTemplates:\n      autocomplete: \"{}{{{{{{prefix}}}}}}{}{{{{{{suffix}}}}}}{}\"",
            marks.prefix, marks.suffix, marks.middle
        )
    };
    format!(
        "models:
  - name: anet
    provider: openai
    model: \"{name}\"
    apiBase: \"{base_url}/v1\"
    apiKey: \"{key}\"
    useLegacyCompletionsEndpoint: true
    roles: [autocomplete]
    defaultCompletionOptions:
      maxTokens: {ANSWER_TOKENS}
    autocompleteOptions:
      maxPromptTokens: {window}
      modelTimeout: {CONTINUE_PATIENCE_MILLISECONDS}{template}"
    )
}

fn in_zed(model: &EditorModel, base_url: &str, key: &str) -> String {
    let EditorModel { name, marks, .. } = model;
    let format = marks.zed;
    format!(
        "\"edit_predictions\": {{
  \"provider\": \"open_ai_compatible_api\",
  \"open_ai_compatible_api\": {{
    \"api_url\": \"{base_url}/v1/completions\",
    \"model\": \"{name}\",
    \"prompt_format\": \"{format}\",
    \"max_output_tokens\": {ANSWER_TOKENS}
  }}
}}
Zed reads the key from the environment it is started in:
ZED_OPEN_AI_COMPATIBLE_EDIT_PREDICTION_API_KEY={key}"
    )
}

fn in_tabby(model: &EditorModel, base_url: &str, key: &str) -> String {
    let name = &model.name;
    format!(
        "[model.completion.http]
kind = \"openai/completion\"
model_name = \"{name}\"
api_endpoint = \"{base_url}/v1\"
api_key = \"{key}\""
    )
}

fn in_twinny(model: &EditorModel, port: u64, key: &str) -> String {
    let EditorModel { name, marks, .. } = model;
    // Left to choose by the name, the plugin asks some of these families in
    // a chat and writes others' marks for some more.
    let template = marks.twinny;
    format!(
        "type          FIM
provider      OpenAI compatible
protocol      http
hostname      127.0.0.1
port          {port}
path          /v1/completions
model         {name}
API key       {key}
FIM template  {template}"
    )
}

fn in_minuet(model: &EditorModel, base_url: &str, key: &str) -> String {
    let name = &model.name;
    format!(
        "require('minuet').setup {{
  provider = 'openai_fim_compatible',
  n_completions = 1,
  context_window = {MINUET_WINDOW_CHARACTERS},
  provider_options = {{
    openai_fim_compatible = {{
      name = 'anet',
      end_point = '{base_url}/v1/completions',
      api_key = function() return '{key}' end,
      model = '{name}',
      optional = {{ max_tokens = {ANSWER_TOKENS} }},
    }},
  }},
}}"
    )
}

fn in_llama_vscode(model: &EditorModel, base_url: &str, key: &str) -> String {
    let EditorModel { name, marks, .. } = model;
    let (before, after) = LLAMA_VSCODE_CHARACTERS;
    let Marks {
        prefix,
        suffix,
        middle,
        ..
    } = marks;
    format!(
        "\"llama-vscode.use_openai_endpoint\": true,
\"llama-vscode.endpoint\": \"{base_url}/v1\",
\"llama-vscode.api_key\": \"{key}\",
\"llama-vscode.openai_client_model\": \"{name}\",
\"llama-vscode.openai_prompt_template\": \"{prefix}{{inputPrefix}}{{prompt}}{suffix}{{inputSuffix}}{middle}\",
\"llama-vscode.n_prefix\": {before},
\"llama-vscode.n_suffix\": {after}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_serve::text_completion::InfillFormat;
    use serde_json::json;

    const BASE_URL: &str = "http://127.0.0.1:11435";

    fn model(name: &str, format: &str, context_tokens: u64) -> EditorModel {
        let listed = json!({
            "text_completion": { "infill_format": format, "completion_only": true },
            "limits": { "context_tokens": context_tokens }
        });
        EditorModel::of(&listed, name.to_string()).expect("the model fills in")
    }

    #[test]
    fn every_format_of_the_engine_has_settings() {
        for format in InfillFormat::names() {
            assert!(marks_of(format).is_some(), "{format}");
        }
        let without = json!({ "text_completion": { "infill_format": null } });
        assert!(EditorModel::of(&without, "m".to_string()).is_none());
        assert!(EditorModel::of(&json!({}), "m".to_string()).is_none());
    }

    #[test]
    fn each_editor_is_given_the_address_the_model_and_the_key() {
        let shown = settings(
            &model("qwen2.5-coder:1.5b", "qwen-coder", 4096),
            BASE_URL,
            11435,
            "the-key",
        );
        assert_eq!(shown.matches("qwen2.5-coder:1.5b").count(), 6, "{shown}");
        assert_eq!(shown.matches("the-key").count(), 6, "{shown}");
        assert_eq!(shown.matches("/v1/completions").count(), 3, "{shown}");
        assert!(shown.contains("maxPromptTokens: 1024"), "{shown}");
        assert!(shown.contains("\"prompt_format\": \"qwen\""), "{shown}");
        assert!(!shown.contains("promptTemplates"), "{shown}");
        assert!(
            shown.contains(
                "<|fim_prefix|>{inputPrefix}{prompt}<|fim_suffix|>{inputSuffix}<|fim_middle|>"
            ),
            "{shown}"
        );
    }

    #[test]
    fn a_name_that_hides_the_family_and_a_small_context_are_made_up_for() {
        let shown = settings(&model("my-model", "starcoder2", 1024), BASE_URL, 1, "k");
        assert!(
            shown.contains(
                "autocomplete: \"<fim_prefix>{{{prefix}}}<fim_suffix>{{{suffix}}}<fim_middle>\""
            ),
            "{shown}"
        );
        assert!(shown.contains("maxPromptTokens: 896"), "{shown}");
        assert!(shown.contains("FIM template  starcoder"), "{shown}");
    }

    #[test]
    fn a_family_an_editor_takes_for_another_is_named_to_it() {
        for (name, format, template) in [
            ("qwen3-coder:30b", "qwen-coder", "codeqwen"),
            ("granite-4.0-micro", "granite-4", "codeqwen"),
        ] {
            let shown = settings(&model(name, format, 4096), BASE_URL, 1, "k");
            assert!(shown.contains(&format!("FIM template  {template}")));
        }
    }
}
