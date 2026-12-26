//! Looser forms of a tool's argument schema (specs/0170, TCL-4). The chat library builds no
//! grammar for some schemas the service accepts; the grammar is then built from a looser form, and
//! the service checks each call against the schema itself.

use serde_json::{json, Map, Value};
use std::iter::Peekable;
use std::str::Chars;

/// The most levels of a schema that the looser form keeps.
const MAX_KEPT_DEPTH: usize = 16;

/// What the chat library takes for a sign of the pattern itself unless a backslash stands before it.
const PATTERN_SIGNS: &str = ".^$|()[]{}*+?";

/// The chat library takes a schema without a type for the first of these it has, and only then for
/// a text with a pattern.
const SCHEMAS_BEFORE_A_PATTERN: [&str; 4] =
    ["properties", "additionalProperties", "items", "prefixItems"];

/// `tools` with the parts of their schemas the chat library may refuse taken out: what is left
/// says which arguments a tool has, their types and their allowed values.
pub(crate) fn with_loosened_parameters(tools: &[Value]) -> Vec<Value> {
    with_parameters(tools, |parameters| loosened(parameters, MAX_KEPT_DEPTH))
}

/// `tools` without the patterns that may take what cannot stand in the text of a call, such as a
/// raw quote: the chat library's grammar would take it too. The service still checks each call
/// against them.
pub(crate) fn without_unsafe_patterns(tools: &[Value]) -> Vec<Value> {
    with_parameters(tools, schema_without_unsafe_patterns)
}

/// `tools` that take any object.
pub(crate) fn with_any_arguments(tools: &[Value]) -> Vec<Value> {
    with_parameters(tools, |_| json!({ "type": "object" }))
}

fn with_parameters(tools: &[Value], change: impl Fn(&Value) -> Value) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut tool = tool.clone();
            if let Some(parameters) = tool
                .get_mut("function")
                .and_then(|function| function.get_mut("parameters"))
            {
                *parameters = change(parameters);
            }
            tool
        })
        .collect()
}

fn schema_without_unsafe_patterns(schema: &Value) -> Value {
    let Value::Object(fields) = schema else {
        return schema.clone();
    };
    let is_unsafe = |keyword: &str, value: &Value| {
        keyword == "pattern" && !value.as_str().is_some_and(is_safe_in_a_call)
    };
    let mut kept: Map<String, Value> = fields
        .iter()
        .filter(|(keyword, value)| !is_unsafe(keyword, value))
        .map(|(keyword, value)| {
            let value = match (keyword.as_str(), value) {
                // Values, not schemas: a `pattern` in them is a name like any other.
                ("enum" | "const" | "default" | "examples", _) => value.clone(),
                ("properties" | "$defs" | "definitions", Value::Object(named)) => named
                    .iter()
                    .map(|(name, schema)| (name.clone(), schema_without_unsafe_patterns(schema)))
                    .collect(),
                (_, Value::Array(schemas)) => {
                    schemas.iter().map(schema_without_unsafe_patterns).collect()
                }
                _ => schema_without_unsafe_patterns(value),
            };
            (keyword.clone(), value)
        })
        .collect();
    let was_a_text_by_its_pattern = fields.contains_key("pattern")
        && !SCHEMAS_BEFORE_A_PATTERN
            .iter()
            .any(|keyword| fields.contains_key(*keyword));
    if was_a_text_by_its_pattern && !fields.contains_key("type") {
        kept.insert("type".to_string(), json!("string"));
    }
    Value::Object(kept)
}

/// Whether all that `pattern` takes can stand in the text of a call as it is. It says yes only to
/// plain characters, sets of them, groups and counts.
fn is_safe_in_a_call(pattern: &str) -> bool {
    let Some(inner) = pattern
        .strip_prefix('^')
        .and_then(|rest| rest.strip_suffix('$'))
    else {
        return false;
    };
    let mut characters = inner.chars().peekable();
    // The chat library does not check that something stands before a `*`.
    let mut may_repeat = false;
    while let Some(character) = characters.next() {
        may_repeat = match character {
            '(' if opens_a_plain_group(&mut characters) => false,
            '|' => false,
            ')' => true,
            '*' | '+' | '?' if may_repeat => false,
            '{' if may_repeat && is_a_count(&mut characters) => false,
            '[' if is_a_safe_set(&mut characters) => true,
            '\\' if is_a_sign(&mut characters) => true,
            _ if is_plain(character) => true,
            _ => return false,
        };
    }
    true
}

fn is_plain(character: char) -> bool {
    character.is_ascii_alphanumeric() || " _-:/,;#@%=".contains(character)
}

/// Reads the `?:` of a group, and refuses any other kind of `(?`.
fn opens_a_plain_group(characters: &mut Peekable<Chars<'_>>) -> bool {
    characters.next_if_eq(&'?').is_none() || characters.next_if_eq(&':').is_some()
}

/// Reads the sign after a backslash.
fn is_a_sign(characters: &mut Peekable<Chars<'_>>) -> bool {
    characters
        .next_if(|sign| PATTERN_SIGNS.contains(*sign))
        .is_some()
}

/// Reads the rest of `{2}`, `{2,}` or `{2,5}`.
fn is_a_count(characters: &mut Peekable<Chars<'_>>) -> bool {
    let count: String = characters.take_while(|next| *next != '}').collect();
    let is_number = |digits: &str| {
        (1..=3).contains(&digits.len()) && digits.bytes().all(|digit| digit.is_ascii_digit())
    };
    match count.split_once(',') {
        None => is_number(&count),
        Some((least, most)) => is_number(least) && (most.is_empty() || is_number(most)),
    }
}

/// Reads the rest of a set such as `[A-Z0-9_-]`. A range may only run within the capitals, the
/// small letters or the digits: `[ -~]` holds the quote and the backslash.
fn is_a_safe_set(characters: &mut Peekable<Chars<'_>>) -> bool {
    let mut range_start = None;
    let mut is_empty = true;
    while let Some(character) = characters.next() {
        match character {
            ']' => return !is_empty,
            '-' if is_empty || characters.peek() == Some(&']') => range_start = None,
            '-' => {
                let range = range_start.take().zip(characters.next());
                if !range.is_some_and(|(first, last)| is_a_plain_range(first, last)) {
                    return false;
                }
            }
            _ if is_plain(character) || ".()*+?".contains(character) => {
                range_start = Some(character);
            }
            _ => return false,
        }
        is_empty = false;
    }
    false
}

fn is_a_plain_range(first: char, last: char) -> bool {
    [
        char::is_ascii_digit,
        char::is_ascii_uppercase,
        char::is_ascii_lowercase,
    ]
    .iter()
    .any(|is_of_the_kind| is_of_the_kind(&first) && is_of_the_kind(&last))
        && first <= last
}

fn any_value() -> Value {
    json!({ "type": ["object", "array", "string", "number", "boolean", "null"] })
}

fn loosened(schema: &Value, depth_left: usize) -> Value {
    let Value::Object(fields) = schema else {
        return any_value();
    };
    if depth_left == 0 {
        return any_value();
    }
    let mut kept = Map::new();
    for (keyword, value) in fields {
        match (keyword.as_str(), value) {
            ("type" | "required" | "enum" | "const", _)
            | ("additionalProperties", Value::Bool(_)) => {
                kept.insert(keyword.clone(), value.clone());
            }
            ("items" | "additionalProperties", Value::Object(_)) => {
                kept.insert(keyword.clone(), loosened(value, depth_left - 1));
            }
            ("properties", Value::Object(properties)) => {
                let properties = properties
                    .iter()
                    .map(|(name, property)| (name.clone(), loosened(property, depth_left - 1)))
                    .collect();
                kept.insert(keyword.clone(), Value::Object(properties));
            }
            ("anyOf" | "oneOf", Value::Array(alternatives)) => {
                let alternatives = alternatives
                    .iter()
                    .map(|alternative| loosened(alternative, depth_left - 1))
                    .collect();
                kept.insert(keyword.clone(), Value::Array(alternatives));
            }
            _ => {}
        }
    }
    if kept.is_empty() {
        any_value()
    } else {
        Value::Object(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(parameters: Value) -> Value {
        json!({ "type": "function", "function": { "name": "find", "parameters": parameters } })
    }

    #[test]
    fn a_loosened_schema_keeps_names_types_and_allowed_values() {
        let strict = tool(json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "pattern": "[A-Z]+", "minLength": 5000 },
                "unit": { "enum": ["kg", "g"], "description": "The unit" },
                "place": { "$ref": "#/$defs/place" },
                "tags": { "type": "array", "items": { "type": "string", "format": "uuid" } }
            },
            "required": ["code"],
            "additionalProperties": false,
            "$defs": { "place": { "type": "string" } }
        }));
        let loosened = with_loosened_parameters(&[strict]);
        assert_eq!(
            loosened[0]["function"]["parameters"],
            json!({
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "unit": { "enum": ["kg", "g"] },
                    "place": any_value(),
                    "tags": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["code"],
                "additionalProperties": false
            })
        );
    }

    #[test]
    fn only_the_unsafe_patterns_of_a_schema_are_taken_out() {
        let schema = |pattern: Option<&str>| {
            let mut code = json!({ "type": "string", "minLength": 2 });
            if let Some(pattern) = pattern {
                code["pattern"] = json!(pattern);
            }
            json!({
                "type": "object",
                "properties": {
                    "pattern": code,
                    "codes": { "type": "array", "items": { "anyOf": [code, { "$ref": "#/$defs/code" }] } },
                    "kind": { "enum": [{ "pattern": "kept" }] }
                },
                "required": ["pattern"],
                "$defs": { "code": code }
            })
        };
        for (pattern, left) in [("^.+$", None), ("^[A-Z]{3}$", Some("^[A-Z]{3}$"))] {
            assert_eq!(
                without_unsafe_patterns(&[tool(schema(Some(pattern)))]),
                [tool(schema(left))]
            );
        }
    }

    #[test]
    fn a_schema_that_is_a_text_by_its_pattern_alone_stays_one() {
        for (schema, left) in [
            (json!({ "pattern": "^.+$" }), json!({ "type": "string" })),
            (
                json!({ "pattern": "^.+$", "items": {} }),
                json!({ "items": {} }),
            ),
            (
                json!({ "pattern": "^.+$", "type": ["string", "null"] }),
                json!({ "type": ["string", "null"] }),
            ),
        ] {
            assert_eq!(schema_without_unsafe_patterns(&schema), left);
        }
    }

    #[test]
    fn a_pattern_is_safe_where_all_it_takes_can_stand_in_a_call() {
        for pattern in [
            "^$",
            "^[A-Z]{3}$",
            "^[A-Za-z0-9_-]+$",
            "^[-a-z.]*$",
            "^[0-9]{4}-[0-9]{2}(-[0-9]{2})?$",
            "^v[0-9]+\\.[0-9]{1,}$",
            "^(?:kg|g|ml)$",
            "^#[0-9a-f]{3,6}$",
        ] {
            assert!(is_safe_in_a_call(pattern), "{pattern}");
        }
        for pattern in [
            "[A-Z]{3}",
            "^.+$",
            "^[^a]$",
            "^[ -~]+$",
            "^[A-z]+$",
            "^[a-9]$",
            "^[a-z-9]$",
            "^[a",
            "^[]$",
            "^\"[a-z]\"$",
            "^a\\\\b$",
            "^\\w+$",
            "^[\\s]$",
            "^\\$",
            "^é$",
            "^a\nb$",
            "^*$",
            "^(*a)$",
            "^a|+$",
            "^a**$",
            "^(?=a)b$",
            "^a{1000}$",
            "^a{,3}$",
            "^{3}$",
        ] {
            assert!(!is_safe_in_a_call(pattern), "{pattern}");
        }
    }

    #[test]
    fn a_schema_deeper_than_the_kept_levels_ends_in_any_value() {
        let mut schema = json!({ "type": "string" });
        for _ in 0..100 {
            schema = json!({ "type": "object", "properties": { "inner": schema } });
        }
        let loosened = with_loosened_parameters(&[tool(schema)]);
        let mut level = &loosened[0]["function"]["parameters"];
        for _ in 0..MAX_KEPT_DEPTH {
            level = &level["properties"]["inner"];
        }
        assert_eq!(*level, any_value());
    }
}
