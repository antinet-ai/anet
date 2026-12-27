//! The limits one model is served with in place of the site's (specs/0171,
//! CDA-14): an agent's conversation needs a longer context, more messages
//! and more tools than other callers, and raising the site's own figures
//! would raise the memory of every model.

use super::AccessControl;
use super::actions::{Action, Resource};
use super::sessions::{ServeSettings, Session};
use super::{SOURCE, store, stored_settings};
use crate::errors::AccessError;
use crate::security_log::{SecurityEvent, SecurityEventKind};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLimits {
    pub context_tokens: u32,
    pub max_response_tokens: u32,
    pub max_messages: u32,
    pub max_tools: u32,
}

impl ModelLimits {
    pub(super) fn refusal(&self) -> Option<&'static str> {
        if !(ServeSettings::MIN_CONTEXT_TOKENS..=ServeSettings::MAX_CONTEXT_TOKENS)
            .contains(&self.context_tokens)
        {
            Some("a model's context size must be between 512 and 262144 tokens")
        } else if !(1..=ServeSettings::MAX_RESPONSE_TOKENS).contains(&self.max_response_tokens) {
            Some("a model's response token limit must be between 1 and 32768")
        } else if self.max_messages == 0 {
            Some("a request to a model must be allowed at least one message")
        } else if self.max_tools == 0 {
            Some("a request to a model must be allowed at least one tool")
        } else {
            None
        }
    }
}

impl ServeSettings {
    /// The figures of these settings that a model may have of its own.
    pub fn limits(&self) -> ModelLimits {
        ModelLimits {
            context_tokens: self.context_tokens,
            max_response_tokens: self.max_response_tokens,
            max_messages: self.max_messages,
            max_tools: self.max_tools,
        }
    }

    /// Whether the context is left to the model and the machine
    /// (specs/0182, RFW-6).
    pub fn context_follows_the_machine(&self) -> bool {
        !self.exact_limits && self.context_tokens == Self::DEFAULT_CONTEXT_TOKENS
    }

    /// Whether the answer limit is left to the context.
    pub fn answer_limit_follows_the_context(&self) -> bool {
        !self.exact_limits && self.max_response_tokens == Self::DEFAULT_RESPONSE_TOKENS
    }

    /// The answer limit of a model served with `context_tokens`
    /// (specs/0182, RFW-4).
    pub fn answer_limit_in(&self, context_tokens: u32) -> u32 {
        if self.answer_limit_follows_the_context() {
            (context_tokens / 2).clamp(Self::DEFAULT_RESPONSE_TOKENS, Self::MAX_RESPONSE_TOKENS)
        } else {
            self.max_response_tokens
        }
    }

    /// These limits as they are, whatever figures they hold.
    pub fn with_limits(mut self, limits: ModelLimits) -> Self {
        self.exact_limits = true;
        self.context_tokens = limits.context_tokens;
        self.max_response_tokens = limits.max_response_tokens;
        self.max_messages = limits.max_messages;
        self.max_tools = limits.max_tools;
        self
    }

    /// The settings the model `name` is served with. The one that explains
    /// decisions stays loaded with its task, so it does not grow into the
    /// memory others need (specs/0182, RFW-1).
    pub fn for_model(self, name: &str) -> Self {
        match self.model_limits.get(name).copied() {
            Some(limits) => self.with_limits(limits),
            None if self.explanation_model.as_deref() == Some(name) => {
                let limits = self.limits();
                self.with_limits(limits)
            }
            None => self,
        }
    }

    pub(super) fn model_limits_refusal(&self) -> Option<&'static str> {
        if self.model_limits.len() > Self::MAX_LIMITED_MODELS {
            return Some("limits may be given for at most 64 models");
        }
        self.model_limits.iter().find_map(|(model, limits)| {
            if model.is_empty() || model.len() > Self::MAX_LIMITED_MODEL_NAME_BYTES {
                return Some("a model with limits is named in 1 to 128 bytes");
            }
            limits.refusal()
        })
    }
}

/// Why a model's limits changed, as the security log states it.
#[derive(Clone, Copy)]
enum LimitsChange {
    Set(ModelLimits),
    Reset,
    ModelRemoved,
}

impl AccessControl {
    /// Gives `model` limits of its own, or the site's again with `None`,
    /// and answers what it had. The other settings stay as they are, so two
    /// callers changing different things do not undo each other.
    pub fn set_model_limits(
        &self,
        session: &Session,
        model: &str,
        limits: Option<ModelLimits>,
    ) -> Result<Option<ModelLimits>, AccessError> {
        self.authorize(session, Action::ChangeSettings, Resource::Engine)?;
        let change = limits.map_or(LimitsChange::Reset, LimitsChange::Set);
        self.change_model_limits(session, model, change)
    }

    /// Forgets the limits of a model whose last version was just removed,
    /// for whoever may remove models.
    pub fn forget_removed_model_limits(
        &self,
        session: &Session,
        model: &str,
    ) -> Result<(), AccessError> {
        self.authorize(session, Action::ImportBundle, Resource::Engine)?;
        self.change_model_limits(session, model, LimitsChange::ModelRemoved)?;
        Ok(())
    }

    fn change_model_limits(
        &self,
        session: &Session,
        model: &str,
        change: LimitsChange,
    ) -> Result<Option<ModelLimits>, AccessError> {
        let mut state = self.lock_state();
        let earlier = state.settings.serve.model_limits.get(model).copied();
        let wanted = match change {
            LimitsChange::Set(limits) => Some(limits),
            LimitsChange::Reset | LimitsChange::ModelRemoved => None,
        };
        if earlier == wanted {
            return Ok(earlier);
        }
        let mut settings = state.settings.clone();
        match wanted {
            Some(limits) => settings
                .serve
                .model_limits
                .insert(model.to_string(), limits),
            None => settings.serve.model_limits.remove(model),
        };
        settings.validate()?;
        self.store.write(
            store::SETTINGS_FILE,
            &stored_settings::to_bytes(&settings).map_err(AccessError::Serialize)?,
        )?;
        state.settings = settings;
        let event = SecurityEvent::new(SecurityEventKind::SettingsChanged, SOURCE)
            .field("principal", self.pseudonym(session.principal())?)
            .field("model", model);
        self.record(match change {
            LimitsChange::Set(limits) => event
                .field("change", "model_limits_set")
                .field("context_tokens", u64::from(limits.context_tokens))
                .field("max_response_tokens", u64::from(limits.max_response_tokens))
                .field("max_messages", u64::from(limits.max_messages))
                .field("max_tools", u64::from(limits.max_tools)),
            LimitsChange::Reset => event.field("change", "model_limits_reset"),
            LimitsChange::ModelRemoved => event.field("change", "model_limits_removed_with_model"),
        })?;
        Ok(earlier)
    }
}
