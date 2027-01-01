//! What the screen offers its caller (specs/0199, TSC-38): an action is
//! offered only while every decision the service needs for it is allowed
//! in the newest answers. The decisions are the service's own (TSC-36);
//! nothing here knows a role.

use super::{Site, State, update::may_pull};

/// What the strip says of a service that does not send the decisions
/// (TSC-39).
pub const OLDER_SERVICE: &str = "the service is of an older release: restart it";

/// An action the caller is not offered, as `?` names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftOut {
    pub action: &'static str,
    /// The command that does it where the screen does not.
    pub command: Option<String>,
}

impl State {
    /// Whether the policy allows the caller `action` on the engine. Where
    /// no service answers there is no decision, and the keys are those of
    /// a site without a service (TSC-3).
    fn is_allowed(&self, action: &str) -> bool {
        self.site == Site::Answering
            && self
                .status
                .caller_may
                .iter()
                .any(|allowed| allowed == action)
    }

    pub fn may_load(&self) -> bool {
        self.is_allowed("LoadModel")
    }

    pub fn may_unload(&self) -> bool {
        self.is_allowed("UnloadModel")
    }

    /// The question whether a model fits needs what an import needs.
    pub fn may_ask_the_fit(&self) -> bool {
        self.is_allowed("ImportBundle")
    }

    /// Removing a loaded model unloads it first.
    pub fn may_remove(&self, name: &str) -> bool {
        self.is_allowed("ImportBundle") && (self.loaded(name).is_none() || self.may_unload())
    }

    /// A chat with a model that is not loaded loads it.
    pub fn may_chat_with(&self, name: &str) -> bool {
        self.site == Site::Answering
            && self.stored(name).is_some_and(|model| model.may_chat)
            && (self.loaded(name).is_some() || self.may_load())
    }

    pub fn may_see_connections(&self) -> bool {
        self.site != Site::Answering || self.is_allowed("ManageConnections")
    }

    /// Whether a pull is offered: where no site answers, the first pull
    /// makes or starts one; a site that answers decides, and a person
    /// signed in with `--as` pulls with the command (TSC-40).
    pub fn offers_a_pull(&self) -> bool {
        match self.site {
            Site::None | Site::ServiceStopped => true,
            Site::Answering => self.signed_in_as.is_none() && self.is_allowed("ImportBundle"),
            Site::NotAskedYet | Site::Failing(_) | Site::SignedOut(_) => false,
        }
    }

    /// A pull that is offered and that the site takes.
    pub fn may_pull_now(&self) -> bool {
        self.offers_a_pull() && may_pull(self)
    }

    /// The actions the caller is not offered on this site, for `?`.
    pub fn left_out(&self) -> Vec<LeftOut> {
        if self.site != Site::Answering {
            return Vec::new();
        }
        let plain = |action| LeftOut {
            action,
            command: None,
        };
        let mut left_out = Vec::new();
        if !self.models.is_empty() && !self.models.iter().any(|model| model.may_chat) {
            left_out.push(plain("chat"));
        }
        if !self.may_load() {
            left_out.push(plain("load"));
        }
        if !self.may_unload() {
            left_out.push(plain("unload"));
        }
        if !self.is_allowed("ImportBundle") {
            left_out.push(plain("remove"));
            left_out.push(plain("pull"));
        } else if let Some(person) = &self.signed_in_as {
            left_out.push(LeftOut {
                action: "pull",
                command: Some(format!("anet pull --as {person}")),
            });
        }
        if !self.may_see_connections() {
            left_out.push(plain("connections"));
        }
        left_out
    }
}
