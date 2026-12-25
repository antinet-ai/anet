use std::collections::HashMap;
use std::sync::LazyLock;

use minijinja::{Environment, Template, Value};
use tracing::trace;

use crate::{
    chat::{Message, Role},
    errors::SelectTemplateError,
    sampler_config::ReasoningEffort,
    template_clock::{RenderingTime, TemplateClock},
    template_markers::prepare_template_text,
};

/// The function a template asks for the time with, which answers with
/// `clock`'s (specs/0176, RDO-6).
fn strftime_now(clock: &TemplateClock) -> Value {
    let clock = clock.clone();
    Value::from_function(move |format: String| {
        clock.read(&format).ok_or_else(|| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("strftime_now cannot write the time as {format:?}"),
            )
        })
    })
}

static MINIJINJA_ENV: LazyLock<Environment> = LazyLock::new(|| {
    let mut env = Environment::new();
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<(), minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );

    // add a bunch of python-isms, like str.split() or dict.get()
    // was introduced in #106 to fix the deepseek chat template
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env
});

pub struct ChatTemplate {
    template: String,
    bos_token: String,
    eos_token: String,
    /// The template reads `content` as a list of typed parts, not a string
    /// (the SmolVLM and other vision templates), found by a probe render at
    /// load as the runtime does; every content is then passed as one text
    /// part (specs/0026, VIS-3).
    typed_content: bool,
    /// The template reads a `reasoning_effort` variable (specs/0139,
    /// RSN-9).
    reads_reasoning_effort: bool,
}

/// The variable a template reads the request's reasoning effort from.
const REASONING_EFFORT_VARIABLE: &str = "reasoning_effort";

/// A content no template writes by itself, looked for in the probe render.
const PROBE_CONTENT: &str = "anet-probe-\u{E001}";

impl ChatTemplate {
    pub fn new(
        original_template: &str,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<Self, minijinja::Error> {
        trace!("Loading chat template: {}", original_template);

        let prepared = prepare_template_text(original_template).into_owned();
        let reads_reasoning_effort = prepared.contains(REASONING_EFFORT_VARIABLE);
        let mut template = Self {
            template: prepared,
            bos_token: bos_token.to_string(),
            eos_token: eos_token.to_string(),
            typed_content: false,
            reads_reasoning_effort,
        };
        let probe = [Message::new_user(PROBE_CONTENT.to_string())];
        let context = ChatTemplateContext::new(HashMap::new());
        let keeps_string_content = template
            .render(&probe, &context)
            .is_ok_and(|rendered| rendered.contains(PROBE_CONTENT));
        if !keeps_string_content {
            template.typed_content = true;
            let rendered = template.render(&probe, &context)?;
            if !rendered.contains(PROBE_CONTENT) {
                return Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    "the chat template writes a user message's content neither as a string nor as typed parts",
                ));
            }
        }
        Ok(template)
    }

    pub(crate) fn bos_token(&self) -> &str {
        &self.bos_token
    }

    pub(crate) fn eos_token(&self) -> &str {
        &self.eos_token
    }

    /// The template's text as it is compiled.
    pub fn source(&self) -> &str {
        &self.template
    }

    /// Whether contents reach the template as typed parts.
    pub fn typed_content(&self) -> bool {
        self.typed_content
    }

    /// The messages as the template reads them. An assistant message's
    /// reasoning is given under both names templates read it by,
    /// `reasoning_content` and `thinking` (specs/0139, RSN-7).
    fn messages_value(&self, messages: &[Message]) -> Value {
        let carries_reasoning = messages.iter().any(|message| message.reasoning().is_some());
        if !self.typed_content && !carries_reasoning {
            return Value::from_serialize(messages);
        }
        if !self.typed_content {
            let with_reasoning: Vec<Value> = messages
                .iter()
                .map(|message| {
                    let mut fields = vec![
                        ("role", Value::from(role_name(message.role()))),
                        ("content", Value::from(message.content())),
                    ];
                    if let Some(reasoning) = message.reasoning() {
                        fields.push(("reasoning_content", Value::from(reasoning)));
                        fields.push(("thinking", Value::from(reasoning)));
                    }
                    Value::from_iter(fields)
                })
                .collect();
            return Value::from(with_reasoning);
        }
        let typed: Vec<Value> = messages
            .iter()
            .map(|message| {
                let part = Value::from_iter([
                    ("type", Value::from("text")),
                    ("text", Value::from(message.content())),
                ]);
                let mut fields = vec![
                    ("role", Value::from(role_name(message.role()))),
                    ("content", Value::from(vec![part])),
                ];
                if let Some(reasoning) = message.reasoning() {
                    fields.push(("reasoning_content", Value::from(reasoning)));
                    fields.push(("thinking", Value::from(reasoning)));
                }
                Value::from_iter(fields)
            })
            .collect();
        Value::from(typed)
    }

    fn get_template(&self) -> Result<Template<'_, '_>, minijinja::Error> {
        MINIJINJA_ENV.template_from_str(&self.template)
    }

    pub fn render(
        &self,
        messages: &[Message],
        ctx: &ChatTemplateContext,
    ) -> Result<String, minijinja::Error> {
        let add_generation_prompt = messages.last().is_some_and(|msg| {
            matches!(
                msg,
                Message::Message {
                    role: Role::User,
                    ..
                }
            )
        });
        self.render_with_opening(messages, ctx, add_generation_prompt)
    }

    /// As [`Self::render`], without the opening of the answer (specs/0176).
    pub(crate) fn render_without_opening(
        &self,
        messages: &[Message],
        ctx: &ChatTemplateContext,
    ) -> Result<String, minijinja::Error> {
        self.render_with_opening(messages, ctx, false)
    }

    fn render_with_opening(
        &self,
        messages: &[Message],
        ctx: &ChatTemplateContext,
        add_generation_prompt: bool,
    ) -> Result<String, minijinja::Error> {
        let template = self.get_template()?;

        // Build context with all template variables merged in
        // We build a Vec of (key, value) pairs and then create the context from it
        let mut context_pairs: Vec<(String, Value)> = vec![
            ("messages".to_string(), self.messages_value(messages)),
            (
                "add_generation_prompt".to_string(),
                Value::from(add_generation_prompt),
            ),
            ("bos_token".to_string(), Value::from(self.bos_token.clone())),
            ("eos_token".to_string(), Value::from(self.eos_token.clone())),
            ("strftime_now".to_string(), strftime_now(&ctx.clock)),
        ];

        // Add all template variables
        for (key, value) in &ctx.template_variables {
            context_pairs.push((key.clone(), Value::from(*value)));
        }
        if let (Some(effort), true) = (ctx.reasoning_effort, self.reads_reasoning_effort) {
            context_pairs.push((
                REASONING_EFFORT_VARIABLE.to_string(),
                Value::from(effort.template_value()),
            ));
        }

        let merged_context = Value::from_iter(context_pairs);
        let rendered_messages = template.render(merged_context)?;
        trace!(
            rendered_bytes = rendered_messages.len(),
            "Rendered template"
        );

        Ok(rendered_messages)
    }
}

pub struct ChatTemplateContext {
    /// Template variables to pass to the chat template (e.g., enable_thinking, etc.)
    pub template_variables: HashMap<String, bool>,
    /// The effort a template that reads `reasoning_effort` is given
    /// (specs/0139, RSN-9).
    pub reasoning_effort: Option<ReasoningEffort>,
    /// What the template takes for the present (specs/0176, RDO-6).
    pub clock: TemplateClock,
}

impl ChatTemplateContext {
    /// Create a new ChatTemplateContext with the given template variables,
    /// at the present time.
    pub fn new(template_variables: HashMap<String, bool>) -> Self {
        Self {
            template_variables,
            reasoning_effort: None,
            clock: TemplateClock::at(RenderingTime::now()),
        }
    }

    pub fn at(mut self, clock: TemplateClock) -> Self {
        self.clock = clock;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.reasoning_effort = effort;
        self
    }
}

fn role_name(role: &Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
    }
}

pub fn select_template(
    model: &anet_lm::model::LmModel,
) -> Result<ChatTemplate, SelectTemplateError> {
    let default_template = model.chat_template(None)?.to_string()?;
    let bos = model.token_to_piece(
        model.token_bos(),
        &mut encoding_rs::UTF_8.new_decoder(),
        true,
        None,
    )?;
    let eos = model.token_to_piece(
        model.token_eos(),
        &mut encoding_rs::UTF_8.new_decoder(),
        true,
        None,
    )?;

    Ok(ChatTemplate::new(&default_template, &bos, &eos)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strftime_now() {
        // huggingface chat template docs say that `strftime_now(format_str)` should be equivalent to `datetime.now().strftime(format_str)`
        // https://huggingface.co/docs/transformers/main/chat_templating#callable-functions

        let strftime_now = |format| {
            TemplateClock::at(RenderingTime::now())
                .read(format)
                .expect("the time is written")
        };
        let result = strftime_now("%Y-%m-%d");
        assert!(
            result.len() == 10,
            "Expected format YYYY-MM-DD to be 10 chars"
        );

        let result = strftime_now("%H:%M:%S");
        assert!(result.len() == 8, "Expected format HH:MM:SS to be 8 chars");
    }

    #[test]
    fn test_render_string_llama3_template() {
        // Llama 3.1 template from the existing test
        let template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}";

        let bos = "<|begin_of_text|>";
        let eos = "<|end_of_text|>";
        let mut template_vars = HashMap::default();
        template_vars.insert("enable_thinking".to_string(), true);
        let ctx = ChatTemplateContext::new(template_vars);

        let chat_template = ChatTemplate::new(template, bos, eos).unwrap();

        // Test 1: Single user message
        let mut messages = vec![Message::new_user("Hello, world!".into())];
        let rendered = chat_template.render(&messages, &ctx).unwrap();

        let expected = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello, world!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        assert_eq!(rendered, expected);

        // Test 2: Add assistant response
        messages.push(Message::new_assistant("Hi there! How can I help?".into()));
        let rendered2 = chat_template.render(&messages, &ctx).unwrap();

        let expected2 = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello, world!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHi there! How can I help?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        assert_eq!(rendered2, expected2);

        // Test 3: Multi-turn conversation
        messages.push(Message::new_user("What's the weather like?".into()));
        messages.push(Message::new_assistant(
            "I don't have access to weather data.".into(),
        ));
        let rendered3 = chat_template.render(&messages, &ctx).unwrap();

        assert!(rendered3.starts_with(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello, world!<|eot_id|>"
        ));
        assert!(rendered3.contains(
            "<|start_header_id|>user<|end_header_id|>\n\nWhat's the weather like?<|eot_id|>"
        ));
        assert!(rendered3.contains("<|start_header_id|>assistant<|end_header_id|>\n\nI don't have access to weather data.<|eot_id|>"));
        assert!(rendered3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        // Test 4: System message (if added first)
        let messages = vec![
            Message::new_system("You are a helpful assistant.".into()),
            Message::new_user("Hi".into()),
        ];
        let rendered4 = chat_template.render(&messages, &ctx).unwrap();

        println!("{:?}", rendered4);

        assert!(rendered4.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>"));
        assert!(rendered4.contains("<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"));
        assert!(rendered4.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    /// specs/0026 VIS-3: a template that reads content as typed parts gets
    /// each content as one text part, so the text and its media markers
    /// reach the render.
    #[test]
    fn typed_content_templates_get_each_content_as_one_text_part() {
        let template = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";
        let chat_template = ChatTemplate::new(template, "<s>", "</s>").unwrap();
        assert!(chat_template.typed_content());
        let ctx = ChatTemplateContext::new(HashMap::new());
        let rendered = chat_template
            .render(
                &[Message::new_user("<__media__>What is this?".to_string())],
                &ctx,
            )
            .unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>User: <__media__>What is this?<end_of_utterance>\nAssistant:"
        );
        let plain = ChatTemplate::new(
            "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}",
            "<s>",
            "</s>",
        )
        .unwrap();
        assert!(!plain.typed_content());
    }

    #[test]
    fn test_render_string_deepseek_template() {
        // DeepSeek template from the existing test
        let template = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜>'}}{% endif %}";

        let bos = "<|bos|>";
        let eos = "<|eos|>";

        let mut template_vars = HashMap::default();
        template_vars.insert("enable_thinking".to_string(), true);
        let ctx = ChatTemplateContext::new(template_vars);

        let chat_template = ChatTemplate::new(template, bos, eos).unwrap();

        // Test 1: Single user message
        let mut messages = vec![Message::new_user("Hello, world!".into())];
        let rendered = chat_template.render(&messages, &ctx).unwrap();

        // render_string sets add_generation_prompt to true for user messages, so <｜Assistant｜> is added
        let expected = "<|bos|><｜User｜>Hello, world!<｜Assistant｜>";
        assert_eq!(rendered, expected);

        // Test 2: Add assistant response
        messages.push(Message::new_assistant("Hi there! How can I help?".into()));
        let rendered2 = chat_template.render(&messages, &ctx).unwrap();

        let expected2 = "<|bos|><｜User｜>Hello, world!<｜Assistant｜>Hi there! How can I help?<｜end▁of▁sentence｜>";
        assert_eq!(rendered2, expected2);

        // Test 3: Assistant message with thinking block
        messages.push(Message::new_user("Can you help me?".into()));
        messages.push(Message::new_assistant(
            "<think>The user is asking for help</think>I'd be happy to assist you!".into(),
        ));
        let rendered3 = chat_template.render(&messages, &ctx).unwrap();

        // The thinking block should be stripped out, only the content after </think> should remain
        assert!(
            rendered3.contains("<｜Assistant｜>I'd be happy to assist you!<｜end▁of▁sentence｜>")
        );
        assert!(!rendered3.contains("<think>"));
        assert!(!rendered3.contains("</think>"));

        // Test 4: System message
        let messages = vec![
            Message::new_system("You are a helpful assistant.".into()),
            Message::new_user("Hi".into()),
        ];
        let rendered4 = chat_template.render(&messages, &ctx).unwrap();

        let expected4 =
            "<|bos|>You are a helpful assistant.<｜User｜>Hi<｜Assistant｜>".to_string();
        assert_eq!(rendered4, expected4);

        // Test 5: Multi-turn conversation
        let messages = vec![
            Message::new_user("What's 2+2?".into()),
            Message::new_assistant("4".into()),
            Message::new_user("Thanks!".into()),
        ];
        let rendered5 = chat_template.render(&messages, &ctx).unwrap();

        let expected5 =
            "<|bos|><｜User｜>What's 2+2?<｜Assistant｜>4<｜end▁of▁sentence｜><｜User｜>Thanks!<｜Assistant｜>";
        assert_eq!(rendered5, expected5);

        // Test 6: Empty messages (no generation prompt by default)
        let messages: Vec<Message> = vec![];
        let rendered6 = chat_template.render(&messages, &ctx).unwrap();

        let expected6 = "<|bos|>";
        assert_eq!(rendered6, expected6);
    }

    #[test]
    fn test_render_string_qwen3_template() {
        // Qwen3 template from the existing test
        let template = "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set content = message.content %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in message.content %}\n                {%- set content = message.content.split('</think>')[-1].lstrip('\\n') %}\n                {%- set reasoning_content = message.content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if loop.index0 > ns.last_query_index %}\n            {%- if loop.last or (not loop.last and reasoning_content) %}\n                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n            {%- else %}\n                {{- '<|im_start|>' + message.role + '\\n' + content }}\n            {%- endif %}\n        {%- else %}\n            {{- '<|im_start|>' + message.role + '\\n' + content }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- message.content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}";

        let bos = "";
        let eos = "";

        let mut template_vars = HashMap::default();
        template_vars.insert("enable_thinking".to_string(), true);
        let ctx = ChatTemplateContext::new(template_vars);
        let chat_template = ChatTemplate::new(template, bos, eos).unwrap();

        // Test 1: Single user message
        let mut messages = vec![Message::new_user("Hi, robot!".into())];
        let rendered = chat_template.render(&messages, &ctx).unwrap();

        let expected = "<|im_start|>user\nHi, robot!<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(rendered, expected);

        // Test 2: Add assistant response with thinking
        messages.push(Message::new_assistant("<think>\nHm... That's a tough cookie. I think the answer is probably 42.\nCould it be something else?\nNah... It's 42!\n</think>\nThe answer is 42!".into()));
        let rendered2 = chat_template.render(&messages, &ctx).unwrap();

        // The thinking block should be included in the output for Qwen3
        let expected2 = "<|im_start|>user\nHi, robot!<|im_end|>\n<|im_start|>assistant\n<think>\nHm... That's a tough cookie. I think the answer is probably 42.\nCould it be something else?\nNah... It's 42!\n</think>\n\nThe answer is 42!<|im_end|>\n";
        assert_eq!(rendered2, expected2);

        // Test 3: System message
        let messages = vec![
            Message::new_system("You are a helpful assistant.".into()),
            Message::new_user("Hello".into()),
        ];
        let rendered3 = chat_template.render(&messages, &ctx).unwrap();

        let expected3 = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(rendered3, expected3);

        // Test 4: Multi-turn conversation
        let messages = vec![
            Message::new_user("What's 2+2?".into()),
            Message::new_assistant("4".into()),
            Message::new_user("Thanks!".into()),
        ];
        let rendered4 = chat_template.render(&messages, &ctx).unwrap();

        let expected4 = "<|im_start|>user\nWhat's 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nThanks!<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(rendered4, expected4);

        // Test 5: Assistant message without thinking
        let messages = vec![
            Message::new_user("Hello".into()),
            Message::new_assistant("Hi there!".into()),
        ];
        let rendered5 = chat_template.render(&messages, &ctx).unwrap();

        // The template now includes empty thinking blocks for assistant messages
        let expected5 = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi there!<|im_end|>\n";
        assert_eq!(rendered5, expected5);
    }

    const ASSISTANT_TURN_MARKERS_TEMPLATE: &str =
        include_str!("../tests/fixtures/chat_templates/assistant_turn_markers.jinja");

    fn two_turn_chat() -> Vec<Message> {
        vec![
            Message::new_system("You are terse.".into()),
            Message::new_user("What is 2+2?".into()),
            Message::new_assistant("<think>Adding two and two.</think>4".into()),
            Message::new_user("And 3+3?".into()),
        ]
    }

    fn render_two_turn_chat(template: &str) -> String {
        let ctx = ChatTemplateContext::new(HashMap::new());
        ChatTemplate::new(template, "<|startoftext|>", "<|im_end|>")
            .unwrap()
            .render(&two_turn_chat(), &ctx)
            .unwrap()
    }

    #[test]
    fn assistant_turn_markers_render_as_if_absent() {
        let without_markers = ASSISTANT_TURN_MARKERS_TEMPLATE
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "");
        let plain_markers = ASSISTANT_TURN_MARKERS_TEMPLATE
            .replace("{%- generation -%}", "{% generation %}")
            .replace("{%- endgeneration -%}", "{% endgeneration %}");
        assert_ne!(without_markers, ASSISTANT_TURN_MARKERS_TEMPLATE);
        assert_ne!(plain_markers, ASSISTANT_TURN_MARKERS_TEMPLATE);

        let expected = "<|startoftext|><|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nAnd 3+3?<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(render_two_turn_chat(&without_markers), expected);
        assert_eq!(
            render_two_turn_chat(ASSISTANT_TURN_MARKERS_TEMPLATE),
            expected
        );
        assert_eq!(render_two_turn_chat(&plain_markers), expected);
    }

    #[test]
    fn a_template_without_markers_is_compiled_as_written() {
        let template = "{%- for message in messages -%}{{ message.content }}{%- endfor -%}";
        let chat_template = ChatTemplate::new(template, "", "").unwrap();
        assert_eq!(chat_template.template, template);
    }

    #[test]
    fn an_unpaired_marker_is_refused_at_load() {
        for template in [
            "{% generation %}{{ messages[0].content }}",
            "{{ messages[0].content }}{% endgeneration %}",
        ] {
            let error = ChatTemplate::new(template, "", "").err().unwrap();
            assert_eq!(
                error.kind(),
                minijinja::ErrorKind::SyntaxError,
                "{template:?}"
            );
        }
    }

    #[test]
    fn marker_words_outside_a_marker_tag_render_unchanged() {
        let ctx = ChatTemplateContext::new(HashMap::new());
        let messages = [Message::new_user("hi".into())];
        let cases = [
            (
                "{{ \"{% generation %}\" }}{{ messages[0].content }}",
                "{% generation %}hi",
            ),
            (
                "{% set generation = 1 %}{{ generation }}{{ messages[0].content }}",
                "1hi",
            ),
        ];
        for (template, expected) in cases {
            let rendered = ChatTemplate::new(template, "", "")
                .unwrap()
                .render(&messages, &ctx)
                .unwrap();
            assert_eq!(rendered, expected, "{template:?}");
        }
    }
}
