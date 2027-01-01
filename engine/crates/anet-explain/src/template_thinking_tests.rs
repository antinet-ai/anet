//! A conversation with tools thinks by itself only where its model's
//! template does (specs/0192, FAM-10).

use std::collections::HashMap;
use std::sync::Arc;

use super::*;
use crate::engine_loop::{EngineSettings, ModelEngine};
use crate::llm::Model;
use crate::sampler_config::{ReasoningEffort, SamplerConfig};
use crate::small_models::{model_with_tokens_and_template, CONTROL_TOKEN, USER_DEFINED_TOKEN};

const THINKS_IF_TOLD: &str = "enable_thinking is defined and enable_thinking";
const THINKS_UNLESS_TOLD: &str = "enable_thinking is not defined or enable_thinking";
const MARKS: [(&str, i32); 6] = [
    ("<|im_start|>", CONTROL_TOKEN),
    ("<|im_end|>", CONTROL_TOKEN),
    ("<think>", USER_DEFINED_TOKEN),
    ("</think>", USER_DEFINED_TOKEN),
    ("<tool_call>", USER_DEFINED_TOKEN),
    ("</tool_call>", USER_DEFINED_TOKEN),
];

/// A template with calls between tags that thinks where `condition` holds.
fn template_that(condition: &str) -> String {
    let conversation = "{%- if tools %}{{- '<|im_start|>system\n' }}{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}{{- '<|im_end|>\n' }}{%- endif %}{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' }}{%- if message.role == 'assistant' %}{{- '<think>\n' + (message.reasoning_content or '') + '\n</think>\n\n' }}{%- endif %}{{- message.content or '' }}{%- for tool_call in message.tool_calls or [] %}{{- '\n\n<tool_call>\n<function=' + tool_call.function.name + '>\n' }}{%- for name, value in tool_call.function.arguments | items %}{{- '<parameter=' + name + '>\n' + value + '\n</parameter>\n' }}{%- endfor %}{{- '</function>\n</tool_call>' }}{%- endfor %}{{- '<|im_end|>\n' }}{%- endfor %}";
    format!(
        "{conversation}{{%- if add_generation_prompt %}}{{{{- '<|im_start|>assistant\n<think>\n' }}}}{{%- if not ({condition}) %}}{{{{- '\n</think>\n\n' }}}}{{%- endif %}}{{%- endif %}}"
    )
}

#[test]
fn a_templates_own_choice_is_read_from_what_it_writes() {
    for (condition, left_off) in [
        (THINKS_IF_TOLD, true),
        (THINKS_UNLESS_TOLD, false),
        ("true", false),
        ("false", false),
    ] {
        let template = ChatTemplate::new(&template_that(condition), "", "").expect("a template");
        assert_eq!(leaves_thinking_off(&template), left_off, "{condition}");
    }
}

fn engine_of(model: &Arc<Model>) -> ModelEngine {
    let settings = EngineSettings {
        context_cells: 1024,
        sequence_count: std::num::NonZeroU32::MIN,
        stored_prefixes: 0,
        prefix_store_bytes: 0,
        max_waiting: 4,
        waiting_limit: std::time::Duration::from_secs(30),
        output_reserve_cells: 16,
        prompt_chunk_beside_answers: 64,
        max_draft_tokens: 0,
        cache: crate::memory::CacheChoice::FULL,
        completion_only: false,
    };
    ModelEngine::start(Arc::clone(model), settings).expect("the engine starts")
}

fn with_tools(switch: Option<bool>, sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        tools: Some(crate::tool_conversation::ToolConversation {
            messages: crate::own_tool_format::trial_messages(),
            tools: crate::own_tool_format::trial_tools(),
            choice: crate::tool_conversation::ToolChoice::Auto,
            several_calls: false,
        }),
        template_variables: switch
            .map(|thinks| HashMap::from([(THINKING_VARIABLE.to_string(), thinks)])),
        sampler_config,
        system_prompt: None,
        history: Vec::new(),
        user_message: String::new(),
        media: Vec::new(),
        max_response_tokens: None,
        fresh_context: true,
        refuse_without_room_for: None,
        owner: "test".to_string(),
    }
}

/// The prompt is that of the template's own choice, and a request that
/// speaks of its thinking is given what it asks for.
#[test]
fn tools_leave_the_thinking_as_the_template_has_it() {
    for (condition, as_if_told) in [(THINKS_IF_TOLD, false), (THINKS_UNLESS_TOLD, true)] {
        let model = model_with_tokens_and_template(&MARKS, &template_that(condition));
        let engine = engine_of(&model);
        let tokens = |switch, sampler| {
            engine
                .tokens(with_tools(switch, sampler))
                .blocking_recv()
                .expect("the engine is up")
                .expect("the prompt is written")
        };
        let greedy = SamplerConfig::greedy;
        let told = |thinks| tokens(Some(thinks), greedy());
        assert_ne!(told(true), told(false), "{condition}");
        assert_eq!(tokens(None, greedy()), told(as_if_told), "{condition}");
        let asked_to_think = [
            greedy().with_reasoning_effort(ReasoningEffort::High),
            greedy().with_thinking_budget(64),
        ];
        for sampler in asked_to_think {
            assert_eq!(tokens(None, sampler), told(true), "{condition}");
        }
    }
}
