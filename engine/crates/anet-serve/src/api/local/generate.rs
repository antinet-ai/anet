//! `/api/generate`: a prompt answered through the model's chat template, or
//! completed as it stands (specs/0172, FIM-6 to FIM-8, FIM-10 and FIM-11).

use super::translate::{
    apply_common, base_request, refuse_what_only_a_chat_applies, refused, user_message,
};
use crate::api::completions::{WantedCompletion, bound_completion_stop};
use crate::api::types::{ApiMessage, ChatCompletionRequest};
use crate::errors::ServeError;
use serde::Deserialize;
use serde_json::{Map, Value};

/// The template that writes the prompt and nothing else, which some callers
/// send in place of `raw`.
const PROMPT_ALONE: &str = "{{ .Prompt }}";

#[derive(Debug, Deserialize)]
pub struct LocalGenerateRequest {
    pub model: String,
    prompt: Option<String>,
    suffix: Option<String>,
    system: Option<String>,
    template: Option<String>,
    context: Option<Vec<i64>>,
    stream: Option<bool>,
    raw: Option<bool>,
    format: Option<Value>,
    keep_alive: Option<Value>,
    images: Option<Vec<String>>,
    options: Option<Map<String, Value>>,
    think: Option<Value>,
}

pub enum WantedAnswer {
    Chat(Box<ChatCompletionRequest>),
    Completion {
        completion: WantedCompletion,
        stream: bool,
    },
}

pub fn wanted(request: LocalGenerateRequest) -> Result<WantedAnswer, ServeError> {
    let template = request.template.unwrap_or_default();
    if !template.is_empty() && template != PROMPT_ALONE {
        return Err(refused(
            "template",
            format!(
                "may only be {PROMPT_ALONE:?}; the model's own chat template is used otherwise"
            ),
        ));
    }
    if request.context.is_some_and(|context| !context.is_empty()) {
        return Err(refused(
            "context",
            "is not supported; send the conversation in /api/chat",
        ));
    }
    let prompt = request.prompt.unwrap_or_default();
    let suffix = request.suffix.filter(|suffix| !suffix.is_empty());
    let system = request.system.unwrap_or_default();
    let images = request.images.unwrap_or_default();
    let format = request.format.filter(|format| format != "");
    let is_raw = request.raw == Some(true) || template == PROMPT_ALONE;
    let has_no_text =
        prompt.is_empty() && suffix.is_none() && system.is_empty() && images.is_empty();

    if is_raw || suffix.is_some() {
        let kind = if is_raw { "a raw prompt" } else { "a suffix" };
        for (field, is_given) in [
            ("suffix", is_raw && suffix.is_some()),
            ("system", !system.is_empty()),
            ("images", !images.is_empty()),
            ("format", format.is_some()),
            (
                "think",
                request
                    .think
                    .as_ref()
                    .is_some_and(|think| *think != Value::Bool(false)),
            ),
        ] {
            if is_given {
                return Err(refused(field, format!("cannot be used with {kind}")));
            }
        }
    } else if !has_no_text {
        let mut messages = Vec::new();
        if !system.is_empty() {
            messages.push(ApiMessage::text("system", system));
        }
        messages.push(user_message(prompt, &images)?);
        let mut chat = base_request(&request.model, messages, request.stream);
        apply_common(
            &mut chat,
            request.options,
            format,
            request.keep_alive,
            request.think,
        )?;
        return Ok(WantedAnswer::Chat(Box::new(chat)));
    }

    let mut options = base_request(&request.model, Vec::new(), request.stream);
    apply_common(
        &mut options,
        request.options,
        None,
        request.keep_alive,
        None,
    )?;
    refuse_what_only_a_chat_applies(&options)?;
    Ok(WantedAnswer::Completion {
        completion: WantedCompletion {
            model: super::store_model_name(&request.model),
            prompt,
            suffix,
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            top_p: options.top_p,
            top_k: options.top_k,
            seed: options.seed,
            stop: bound_completion_stop(options.stop)?,
            keep_alive: options.keep_alive,
        },
        // This API streams unless told not to.
        stream: request.stream.unwrap_or(true),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn wanted_of(body: Value) -> Result<WantedAnswer, ServeError> {
        wanted(serde_json::from_value(body).unwrap())
    }

    fn completion_of(body: Value) -> (WantedCompletion, bool) {
        match wanted_of(body).unwrap() {
            WantedAnswer::Completion { completion, stream } => (completion, stream),
            WantedAnswer::Chat(_) => panic!("a chat was made of a completion"),
        }
    }

    fn refusal_of(body: Value) -> String {
        match wanted_of(body) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("the request was taken"),
        }
    }

    #[test]
    fn a_prompt_alone_is_still_a_chat() {
        let body = json!({"model": "m", "prompt": "p", "system": "be brief", "stream": false,
            "suffix": "", "raw": null, "template": null, "context": null, "images": null,
            "format": "", "think": null, "options": null, "keep_alive": null});
        let WantedAnswer::Chat(request) = wanted_of(body).unwrap() else {
            panic!("a completion was made of a chat");
        };
        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.stream, Some(false));
        assert!(request.response_format.is_none());
    }

    #[test]
    fn a_raw_prompt_is_completed_as_it_stands() {
        for raw in [json!({"raw": true}), json!({"template": PROMPT_ALONE})] {
            let mut body = json!({"model": "qwen2.5-coder:1.5b", "prompt": "fn main", "stream": false,
                "think": false, "keep_alive": 1800,
                "options": {"num_predict": 64, "temperature": 0.2, "stop": ["\n\n", "//"]}});
            body.as_object_mut()
                .unwrap()
                .extend(raw.as_object().unwrap().clone());
            let (completion, stream) = completion_of(body);
            assert!(!stream);
            assert_eq!(completion.model, "qwen2.5-coder-1.5b");
            assert_eq!(completion.prompt, "fn main");
            assert_eq!(completion.suffix, None);
            assert_eq!(completion.max_tokens, Some(64));
            assert_eq!(completion.temperature, Some(0.2));
            assert_eq!(completion.stop, ["\n\n", "//"]);
            assert_eq!(completion.keep_alive, Some(1800));
        }
    }

    #[test]
    fn a_suffix_is_taken_and_streams_unless_told_not_to() {
        let (completion, stream) =
            completion_of(json!({"model": "m", "prompt": "a", "suffix": "b"}));
        assert!(stream);
        assert_eq!(completion.suffix.as_deref(), Some("b"));
        assert_eq!(completion.max_tokens, None);
        assert_eq!(completion.temperature, None);
    }

    #[test]
    fn a_request_without_a_text_only_loads_the_model() {
        for body in [
            json!({"model": "m"}),
            json!({"model": "m", "prompt": "", "raw": true}),
            json!({"model": "m", "prompt": null, "suffix": "", "keep_alive": -1}),
        ] {
            let (completion, _) = completion_of(body);
            assert!(completion.prompt.is_empty() && completion.suffix.is_none());
        }
        let with_system = json!({"model": "m", "system": "be brief"});
        assert!(matches!(
            wanted_of(with_system).unwrap(),
            WantedAnswer::Chat(_)
        ));
    }

    #[test]
    fn what_a_completion_cannot_take_is_refused_by_name() {
        for (field, value) in [
            ("suffix", json!("s")),
            ("system", json!("s")),
            ("images", json!(["aGk="])),
            ("format", json!("json")),
            ("think", json!(true)),
        ] {
            let mut body = json!({"model": "m", "prompt": "p", "raw": true});
            body[field] = value.clone();
            let refusal = refusal_of(body);
            assert!(refusal.contains(field), "{refusal}");
            if field != "suffix" {
                let mut body = json!({"model": "m", "prompt": "p", "suffix": "s"});
                body[field] = value;
                let refusal = refusal_of(body);
                assert!(refusal.contains(field), "{refusal}");
            }
        }
        let other = refusal_of(json!({"model": "m", "prompt": "p", "template": "{{ .System }}"}));
        assert!(other.contains("template"), "{other}");
        let context = refusal_of(json!({"model": "m", "prompt": "p", "raw": true, "context": [1]}));
        assert!(context.contains("context"), "{context}");
    }
}
