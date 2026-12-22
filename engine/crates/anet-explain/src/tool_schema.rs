//! Looser forms of a tool's argument schema (specs/0170, TCL-4). The chat library builds no
//! grammar for some schemas the service accepts; the grammar is then built from a looser form, and
//! the service checks each call against the schema itself.

use serde_json::{json, Map, Value};

/// The most levels of a schema that the looser form keeps.
const MAX_KEPT_DEPTH: usize = 16;

/// `tools` with the parts of their schemas the chat library may refuse taken out: what is left
/// says which arguments a tool has, their types and their allowed values.
pub(crate) fn with_loosened_parameters(tools: &[Value]) -> Vec<Value> {
    with_parameters(tools, |parameters| loosened(parameters, MAX_KEPT_DEPTH))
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
