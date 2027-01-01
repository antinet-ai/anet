//! What the screen offers its caller (specs/0199, TSC-38): an action is
//! offered only while every decision the service needs for it is allowed
//! in the newest answers. The decisions are the service's own (TSC-36);
//! nothing here knows a role.

use super::{Card, Request, Site, State, update::may_pull};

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

    /// Where no site answers yet the view opens on nothing, as before; a
    /// site that answers decides; a service that is older, refuses or has
    /// signed the person out is asked nothing.
    pub fn may_see_connections(&self) -> bool {
        match self.site {
            Site::NotAskedYet | Site::None | Site::ServiceStopped => true,
            Site::Answering => self.is_allowed("ManageConnections"),
            Site::Failing(_) | Site::SignedOut(_) => false,
        }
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
        let plain = |action| LeftOut {
            action,
            command: None,
        };
        match self.site {
            Site::Answering => {}
            // Nothing has been decided for a site that does not answer.
            Site::NotAskedYet | Site::None | Site::ServiceStopped => return Vec::new(),
            Site::Failing(_) | Site::SignedOut(_) => {
                return ["chat", "load", "unload", "remove", "pull", "connections"]
                    .map(plain)
                    .to_vec();
            }
        }
        let mut left_out = Vec::new();
        if !self.models.is_empty() && !self.models.iter().any(|model| model.may_chat) {
            left_out.push(plain("chat"));
        }
        // A load follows a fit that says yes, and the fit needs what an
        // import needs.
        if !(self.may_load() && self.may_ask_the_fit()) {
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

    /// The screen asks the service every second, which keeps a session in
    /// use for as long as the screen is open. So a person who pressed no
    /// key for the site's idle limit is signed out by the screen itself
    /// (TSC-45).
    pub(super) fn sign_out_when_left_alone(&mut self) -> Vec<Request> {
        let limit = self.status.session_idle_seconds;
        let is_left_alone = self.signed_in_as.is_some()
            && self.site == Site::Answering
            && limit > 0
            && self.seconds_without_a_key >= limit;
        if !is_left_alone {
            return Vec::new();
        }
        let unused_for = if limit >= 60 {
            format!("{} minutes", limit / 60)
        } else {
            format!("{limit} seconds")
        };
        self.site = Site::SignedOut(format!("signed out after {unused_for} without a key"));
        self.card = Card::Resting;
        vec![Request::SignOut]
    }
}
