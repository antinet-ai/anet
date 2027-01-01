//! What the policy allows a caller, asked only so that a screen knows what
//! to offer (specs/0199, TSC-36, TSC-37). No action is asked for here, so
//! nothing is recorded; the action's own check records it when it is taken.

use super::actions::{Action, ResourceEntity};
use super::policy::Outcome;
use super::principals::PrincipalRecord;
use super::sessions::Session;
use super::{AccessControl, State};
use crate::errors::AccessError;

/// The actions on the engine a screen offers or leaves out.
const OFFERED_ON_THE_ENGINE: [Action; 4] = [
    Action::LoadModel,
    Action::UnloadModel,
    Action::ImportBundle,
    Action::ManageConnections,
];

impl AccessControl {
    /// Those of load, unload, import and managing connections that the
    /// policy allows the caller on the engine now.
    pub fn offered_on_the_engine(&self, session: &Session) -> Result<Vec<Action>, AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)?;
        let principal = principal_of(&state, session)?;
        let mut offered = Vec::with_capacity(OFFERED_ON_THE_ENGINE.len());
        for action in OFFERED_ON_THE_ENGINE {
            if self.is_offered(&state, principal, action, &ResourceEntity::Engine)? {
                offered.push(action);
            }
        }
        Ok(offered)
    }

    /// Whether the policy allows the caller to chat with each of `models`
    /// now, in their order.
    pub fn may_chat_with(
        &self,
        session: &Session,
        models: &[&str],
    ) -> Result<Vec<bool>, AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)?;
        let principal = principal_of(&state, session)?;
        models
            .iter()
            .map(|model| {
                let resource = ResourceEntity::Model((*model).to_string());
                self.is_offered(&state, principal, Action::Chat, &resource)
            })
            .collect()
    }

    /// A rule that errors would hide its own fault if it counted as a no,
    /// since nobody tries what is not offered; it counts as offered, and
    /// `authorize` refuses and records it when the action is tried.
    fn is_offered(
        &self,
        state: &State,
        principal: &PrincipalRecord,
        action: Action,
        resource: &ResourceEntity,
    ) -> Result<bool, AccessError> {
        let outcome = self.engine.decide(
            &state.policies,
            principal,
            action,
            resource,
            None,
            self.clock.now(),
        )?;
        Ok(match outcome {
            Outcome::Allowed { .. } | Outcome::Errored { .. } => true,
            Outcome::Denied { .. } => false,
        })
    }
}

fn principal_of<'state>(
    state: &'state State,
    session: &Session,
) -> Result<&'state PrincipalRecord, AccessError> {
    state
        .principals
        .get(session.principal())
        .ok_or_else(|| AccessError::UnknownPrincipal(session.principal().to_string()))
}
