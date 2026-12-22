//! References inside a tool's parameters once the parameters stand inside
//! the answer's schema (specs/0170, TCL-4). `#/$defs/shop` is written from
//! the root of the parameters, and the answer's schema has another root.

use serde_json::{Map, Value};

/// Fields that hold data and no schema, where `$ref` is only a word.
const DATA_FIELDS: [&str; 4] = ["const", "enum", "default", "examples"];
/// Fields that hold schemas by a name the tool's author chose.
const NAMED_SCHEMA_FIELDS: [&str; 5] = [
    "properties",
    "patternProperties",
    "dependentSchemas",
    "$defs",
    "definitions",
];

/// `parameters` with every reference to its own root written from the root
/// of a schema that holds it at `place`, such as `#/properties/arguments`.
pub fn with_references_from(parameters: &Value, place: &str) -> Value {
    let mut parameters = parameters.clone();
    move_references(&mut parameters, place);
    parameters
}

fn move_references(schema: &mut Value, place: &str) {
    match schema {
        Value::Array(schemas) => {
            for schema in schemas {
                move_references(schema, place);
            }
        }
        // A schema with an identifier is the root of its own references.
        Value::Object(fields) if !fields.contains_key("$id") => move_in_fields(fields, place),
        _ => {}
    }
}

fn move_in_fields(fields: &mut Map<String, Value>, place: &str) {
    for (name, field) in fields {
        match field {
            Value::String(reference) if name == "$ref" => {
                if let Some(from_the_root) = reference.strip_prefix('#')
                    && (from_the_root.is_empty() || from_the_root.starts_with('/'))
                {
                    *reference = format!("{place}{from_the_root}");
                }
            }
            Value::Object(named) if NAMED_SCHEMA_FIELDS.contains(&name.as_str()) => {
                for schema in named.values_mut() {
                    move_references(schema, place);
                }
            }
            _ if DATA_FIELDS.contains(&name.as_str()) => {}
            _ => move_references(field, place),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn references_follow_the_parameters_and_data_stays_as_it_is() {
        let parameters = json!({
            "properties": {
                "shop": { "$ref": "#/$defs/shop" },
                "all": { "$ref": "#" },
                "enum": { "items": { "$ref": "#/$defs/shop" } },
                "word": { "enum": [{ "$ref": "#/$defs/shop" }], "default": { "$ref": "#" } },
                "named": { "$ref": "#shop" },
                "apart": { "$id": "shop.json", "items": { "$ref": "#/$defs/town" } }
            },
            "$defs": { "shop": { "anyOf": [{ "$ref": "#/$defs/town" }] }, "town": {} }
        });
        assert_eq!(
            with_references_from(&parameters, "#/items"),
            json!({
                "properties": {
                    "shop": { "$ref": "#/items/$defs/shop" },
                    "all": { "$ref": "#/items" },
                    "enum": { "items": { "$ref": "#/items/$defs/shop" } },
                    "word": { "enum": [{ "$ref": "#/$defs/shop" }], "default": { "$ref": "#" } },
                    "named": { "$ref": "#shop" },
                    "apart": { "$id": "shop.json", "items": { "$ref": "#/$defs/town" } }
                },
                "$defs": { "shop": { "anyOf": [{ "$ref": "#/items/$defs/town" }] }, "town": {} }
            })
        );
    }
}
