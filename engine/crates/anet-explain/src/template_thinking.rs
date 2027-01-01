//! Whether a model thinks in a request that does not say (specs/0192,
//! FAM-10): as its chat template has it. The library that writes a
//! conversation with tools is always told one or the other, and a template
//! told to think where it would not by itself writes another prompt than the
//! model's makers do.

use std::collections::HashMap;

use crate::chat::{CompletionRequest, Message};
use crate::own_tool_format::THINKING_VARIABLE;
use crate::template::{ChatTemplate, TemplateSettings};

/// Whether `template` switches the thinking off where nothing is said of it.
/// Not so for one that ignores the switch, or that cannot be asked because
/// it does not write a plain question.
pub(crate) fn leaves_thinking_off(template: &ChatTemplate) -> bool {
    let question = [Message::new_user("trial".to_string())];
    let prompt_with = |switch: Option<bool>| {
        let variables =
            switch.map(|thinks| HashMap::from([(THINKING_VARIABLE.to_string(), thinks)]));
        let settings = TemplateSettings {
            variables: variables.as_ref(),
            ..TemplateSettings::none()
        };
        template.render(&question, &settings)
    };
    let (Ok(unsaid), Ok(off), Ok(on)) = (
        prompt_with(None),
        prompt_with(Some(false)),
        prompt_with(Some(true)),
    ) else {
        return false;
    };
    unsaid == off && off != on
}

/// Says for `request` that the model does not think, unless the request
/// speaks of its thinking: by the switch, an effort or a number of tokens.
pub(crate) fn leave_thinking_off(request: &mut CompletionRequest) {
    let sampler = &request.sampler_config;
    if sampler.reasoning_effort.is_some() || sampler.thinking_budget.is_some() {
        return;
    }
    request
        .template_variables
        .get_or_insert_default()
        .entry(THINKING_VARIABLE.to_string())
        .or_insert(false);
}

#[cfg(test)]
#[path = "template_thinking_tests.rs"]
mod tests;
