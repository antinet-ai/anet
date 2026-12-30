//! The environment a chat template is compiled in: Jinja2 as Hugging Face's
//! `transformers` sets it up, which is what templates are written for
//! (specs/0183, CCO-2, CCO-4 and CCO-13).

use minijinja::value::Kwargs;
use minijinja::{Environment, Error, ErrorKind, Value};
use minijinja_contrib::pycompat::unknown_method_callback;

use crate::python_json::{PythonJson, LONGEST_INDENT};

/// Without an extension, so the library escapes nothing for HTML.
const TEMPLATE_NAME: &str = "chat_template";

/// What a template says when it refuses a conversation with
/// `raise_exception`, as the source of the rendering error.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct TemplateRefusal {
    message: String,
}

impl TemplateRefusal {
    /// The refusal behind `error`, `None` where the template itself is at
    /// fault.
    pub fn found_in(error: &Error) -> Option<&Self> {
        let mut source = std::error::Error::source(error);
        while let Some(cause) = source {
            if let Some(refusal) = cause.downcast_ref() {
                return Some(refusal);
            }
            source = cause.source();
        }
        None
    }
}

/// One template, compiled when its model loads and kept.
pub(crate) struct CompiledTemplate {
    environment: Environment<'static>,
}

impl CompiledTemplate {
    pub(crate) fn new(template: String) -> Result<Self, Error> {
        let mut environment = Environment::new();
        environment.set_trim_blocks(true);
        environment.set_lstrip_blocks(true);
        environment.set_unknown_method_callback(unknown_method_callback);
        environment.add_function("raise_exception", raise_exception);
        environment.add_filter("tojson", tojson);
        for name in ["length", "count"] {
            environment.add_filter(name, length);
        }
        environment.add_template_owned(TEMPLATE_NAME, template)?;
        Ok(Self { environment })
    }

    pub(crate) fn render(&self, variables: Value) -> Result<String, Error> {
        self.environment
            .get_template(TEMPLATE_NAME)?
            .render(variables)
    }
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message.clone())
        .with_source(TemplateRefusal { message }))
}

/// A variable that is not set has no items in Jinja2, and templates ask for
/// their number to tell whether a conversation has tools.
fn length(value: Value) -> Result<usize, Error> {
    if value.is_undefined() {
        return Ok(0);
    }
    value.len().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("a value of type {} has no length", value.kind()),
        )
    })
}

/// `json.dumps` with the arguments `transformers` gives the filter. The
/// text goes into a prompt, so nothing in it is escaped for HTML.
fn tojson(value: Value, arguments: Kwargs) -> Result<Value, Error> {
    let indent = arguments.get::<Option<usize>>("indent")?;
    let separators = arguments.get::<Option<Vec<String>>>("separators")?;
    let ascii_only = arguments
        .get::<Option<bool>>("ensure_ascii")?
        .unwrap_or(false);
    let sort_keys = arguments.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    arguments.assert_all_used()?;

    if indent.is_some_and(|spaces| spaces > LONGEST_INDENT) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson indents by at most {LONGEST_INDENT} spaces"),
        ));
    }
    let mut style = PythonJson::new(indent, ascii_only);
    if let Some(separators) = separators {
        let [between_items, after_key] = <[String; 2]>::try_from(separators).map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "tojson takes two separators, one between items and one after a key",
            )
        })?;
        style = style.with_separators(between_items, after_key);
    }
    style
        .written(&value, sort_keys)
        .map(Value::from_safe_string)
        .map_err(|error| {
            Error::new(
                ErrorKind::BadSerialization,
                "tojson cannot write this value",
            )
            .with_source(error)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered(template: &str) -> Result<String, Error> {
        CompiledTemplate::new(template.to_string())?.render(Value::from_serialize(
            serde_json::json!({ "bos_token": "<s>", "words": ["a", "b", "stop", "c"] }),
        ))
    }

    #[test]
    fn a_block_tag_leaves_no_line_behind() {
        let template = "{% if true %}\n    {% set word = 'one' %}\n{{ word }}\n{% endif %}\nend";
        assert_eq!(rendered(template).unwrap(), "one\nend");
    }

    #[test]
    fn a_loop_can_be_left_and_a_turn_skipped() {
        let template = "{% for word in words %}{% if word == 'a' %}{% continue %}{% endif %}\
                        {% if word == 'stop' %}{% break %}{% endif %}{{ word }}{% endfor %}";
        assert_eq!(rendered(template).unwrap(), "b");
    }

    #[test]
    fn a_refusal_by_the_template_is_told_from_a_fault_in_it() {
        let refused = rendered("{{ raise_exception('Roles must alternate') }}").unwrap_err();
        assert_eq!(
            TemplateRefusal::found_in(&refused).map(ToString::to_string),
            Some("Roles must alternate".to_string())
        );
        assert!(refused.to_string().contains("Roles must alternate"));

        let fault = rendered("{{ words.missing.name }}").unwrap_err();
        assert!(TemplateRefusal::found_in(&fault).is_none());
    }

    /// specs/0192, FAM-10: what Muse, GLM-5.2 and Apriel 1.5 write, as Jinja2
    /// 3.1.6 reads it.
    #[test]
    fn expressions_of_published_templates_are_read() {
        let cases = [
            (
                "{% set state = namespace(name=words[0] if words else 'none') %}{{ state.name }}",
                "a",
            ),
            ("{% set pair = {'x': [{'y': 7}]} %}{{ pair.x.0.y }}", "7"),
            ("{{ 1.5 + 2.0 }}", "3.5"),
            ("{{ tools | length }} {{ tools | count }}", "0 0"),
            ("{{ words | length }} {{ 'été' | count }}", "4 3"),
        ];
        for (template, expected) in cases {
            assert_eq!(rendered(template).unwrap(), expected, "{template}");
        }
        assert!(rendered("{{ 7 | length }}").is_err());
        assert!(rendered("{{ none | length }}").is_err());
    }

    /// The expected texts are what Python 3's `json.dumps` writes for the
    /// same value and arguments.
    #[test]
    fn json_is_written_as_python_writes_it() {
        let value = r#"{"name": "<b>&'é'</b>", "b": [1, 2.5, true, none], "a": {}, "empty": []}"#;
        let cases = [
            (
                "",
                r#"{"name": "<b>&'é'</b>", "b": [1, 2.5, true, null], "a": {}, "empty": []}"#,
            ),
            (
                "ensure_ascii=true",
                r#"{"name": "<b>&'\u00e9'</b>", "b": [1, 2.5, true, null], "a": {}, "empty": []}"#,
            ),
            (
                "sort_keys=true",
                r#"{"a": {}, "b": [1, 2.5, true, null], "empty": [], "name": "<b>&'é'</b>"}"#,
            ),
            (
                "separators=(',', ':')",
                r#"{"name":"<b>&'é'</b>","b":[1,2.5,true,null],"a":{},"empty":[]}"#,
            ),
            (
                "indent=2",
                "{\n  \"name\": \"<b>&'é'</b>\",\n  \"b\": [\n    1,\n    2.5,\n    true,\n    null\n  ],\n  \"a\": {},\n  \"empty\": []\n}",
            ),
            (
                "indent=0, separators=(', ', ':')",
                "{\n\"name\":\"<b>&'é'</b>\", \n\"b\":[\n1, \n2.5, \ntrue, \nnull\n], \n\"a\":{}, \n\"empty\":[]\n}",
            ),
        ];
        for (arguments, expected) in cases {
            let template = format!("{{{{ {value} | tojson({arguments}) }}}}");
            assert_eq!(rendered(&template).unwrap(), expected, "{arguments}");
        }
    }

    #[test]
    fn json_arguments_that_are_not_pythons_are_refused() {
        for arguments in [
            "indent=257",
            "indent=-1",
            "4",
            "colour=true",
            "separators=(',',)",
        ] {
            let template = format!("{{{{ words | tojson({arguments}) }}}}");
            assert!(rendered(&template).is_err(), "{arguments}");
        }
        assert!(rendered("{{ words | tojson(indent=256) }}").is_ok());
    }
}
