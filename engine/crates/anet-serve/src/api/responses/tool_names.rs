//! The one name a function in a namespace has for the model, and the way
//! back from it (specs/0171, CDA-30).

use super::request::bound;
use crate::api::tools::MAX_TOOL_NAME_BYTES;
use crate::errors::ServeError;
use anet_trust::Sha256Digest;
use std::collections::HashMap;

const BETWEEN: &str = "__";
const HASH_CHARACTERS: usize = 16;

/// The same for a tool and for an earlier call to it, whose tool a later
/// request may no longer name.
pub(super) fn given_name(namespace: &str, name: &str) -> Result<String, ServeError> {
    let whole = format!("{namespace}{BETWEEN}{name}");
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
    if namespace.is_empty() || name.is_empty() || !whole.chars().all(allowed) {
        return Err(bound(
            "tools",
            format!(
                "function {name:?} of namespace {namespace:?}: both names are letters, digits, '_' and '-'"
            ),
        ));
    }
    if whole.len() <= MAX_TOOL_NAME_BYTES {
        return Ok(whole);
    }
    let hash = Sha256Digest::of_bytes(whole.as_bytes()).to_string();
    let kept = MAX_TOOL_NAME_BYTES - HASH_CHARACTERS - 1;
    Ok(format!("{}_{}", &whole[..kept], &hash[..HASH_CHARACTERS]))
}

/// What the names the model was given stand for.
#[derive(Clone, Debug, Default)]
pub(super) struct ToolNames(HashMap<String, (String, String)>);

impl ToolNames {
    pub(super) fn give(&mut self, namespace: &str, name: &str) -> Result<String, ServeError> {
        let given = given_name(namespace, name)?;
        self.0
            .insert(given.clone(), (namespace.to_string(), name.to_string()));
        Ok(given)
    }

    /// The namespace, where the tool came in one, and its name there.
    pub(super) fn of<'a>(&'a self, given: &'a str) -> (Option<&'a str>, &'a str) {
        match self.0.get(given) {
            Some((namespace, name)) => (Some(namespace), name),
            None => (None, given),
        }
    }
}
