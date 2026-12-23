//! The address of this computer that a personal site's owner opened for
//! editors, and the hash of the key it takes (specs/0172, FIM-36, FIM-38,
//! FIM-41).

use super::actions::{Action, Resource};
use super::bindings::PeerAccount;
use super::principals::Credential;
use super::roles::PrincipalKind;
use super::sessions::{Session, SiteProfile};
use super::{AccessControl, SOURCE, State, store};
use crate::Sha256Digest;
use crate::errors::AccessError;
use crate::security_log::{SecurityEvent, SecurityEventKind};
use serde::{Deserialize, Serialize};

const EDITOR_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditorAddress {
    /// On 127.0.0.1.
    pub port: u16,
    pub key_sha256: Sha256Digest,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EditorFile {
    format_version: u32,
    address: Option<EditorAddress>,
}

impl EditorFile {
    pub(super) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let file: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        if file.format_version != EDITOR_FORMAT_VERSION {
            return Err(format!(
                "format version {} is not {EDITOR_FORMAT_VERSION}",
                file.format_version
            ));
        }
        if file.address.is_some_and(|address| address.port == 0) {
            return Err("the port is 0".to_string());
        }
        Ok(file)
    }

    fn to_bytes(address: Option<EditorAddress>) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec_pretty(&Self {
            format_version: EDITOR_FORMAT_VERSION,
            address,
        })
    }
}

impl State {
    /// Whether `name` is the person a personal site belongs to (specs/0147,
    /// TWI-14).
    pub(super) fn is_owner(&self, name: &str) -> bool {
        self.settings.profile == SiteProfile::Personal
            && self.principals.get(name).is_some_and(|record| {
                record.kind == PrincipalKind::Person
                    && record.credential == Credential::OperatingSystemAccount
            })
    }
}

impl AccessControl {
    /// The address editors use, where the site is personal and its owner has
    /// switched it on.
    pub fn editor_address(&self) -> Option<EditorAddress> {
        let state = self.lock_state();
        (state.settings.profile == SiteProfile::Personal)
            .then_some(state.editor.address)
            .flatten()
    }

    /// The computer account a personal site's owner signs in as.
    pub fn owner_account(&self) -> Option<PeerAccount> {
        let state = self.lock_state();
        state
            .bindings
            .all()
            .into_iter()
            .find(|binding| state.is_owner(&binding.principal))
            .map(|binding| binding.account)
    }

    /// Whether `session` may open, change and close the address: only a
    /// personal site has one, and only its owner decides on it (FIM-44).
    pub fn check_editor_change(&self, session: &Session) -> Result<(), AccessError> {
        if self.settings().profile != SiteProfile::Personal {
            return Err(AccessError::EditorAddressNotOffered);
        }
        self.authorize(session, Action::ChangeSettings, Resource::Engine)?;
        if !self.lock_state().is_owner(session.principal()) {
            return Err(AccessError::EditorAddressNotOffered);
        }
        Ok(())
    }

    pub fn set_editor_address(
        &self,
        session: &Session,
        address: EditorAddress,
    ) -> Result<(), AccessError> {
        self.check_editor_change(session)?;
        if address.port == 0 {
            return Err(AccessError::EditorPort);
        }
        let mut state = self.lock_state();
        let earlier = state.editor.address;
        if earlier == Some(address) {
            return Ok(());
        }
        self.write_editor_address(&mut state, Some(address))?;
        drop(state);
        let recorded = self.record_opening(session, earlier, address);
        if recorded.is_err() {
            // Nobody was shown the new key, and the earlier one still counts.
            self.write_editor_address(&mut self.lock_state(), earlier)?;
        }
        recorded
    }

    fn record_opening(
        &self,
        actor: &Session,
        earlier: Option<EditorAddress>,
        address: EditorAddress,
    ) -> Result<(), AccessError> {
        if earlier.is_some_and(|earlier| earlier.key_sha256 != address.key_sha256) {
            self.record_editor_change(actor, SecurityEventKind::EditorKeyReplaced, address.port)?;
        }
        if earlier.is_none_or(|earlier| earlier.port != address.port) {
            self.record_editor_change(actor, SecurityEventKind::EditorAddressOpened, address.port)?;
        }
        Ok(())
    }

    /// Closes the address and forgets its key. Answers whether it was open.
    pub fn remove_editor_address(&self, session: &Session) -> Result<bool, AccessError> {
        self.check_editor_change(session)?;
        self.close_editor_address(session)
    }

    /// A site that turns into an enterprise site loses its address, whose
    /// key nobody would then answer for (FIM-44).
    pub(super) fn close_editor_address(&self, actor: &Session) -> Result<bool, AccessError> {
        let mut state = self.lock_state();
        let Some(earlier) = state.editor.address else {
            return Ok(false);
        };
        self.write_editor_address(&mut state, None)?;
        drop(state);
        self.record_editor_change(actor, SecurityEventKind::EditorAddressClosed, earlier.port)?;
        Ok(true)
    }

    /// The state in memory takes the address only once the file holds it
    /// (specs/0144, LCF-1).
    fn write_editor_address(
        &self,
        state: &mut State,
        address: Option<EditorAddress>,
    ) -> Result<(), AccessError> {
        let bytes = EditorFile::to_bytes(address).map_err(AccessError::Serialize)?;
        self.store.write(store::EDITOR_FILE, &bytes)?;
        state.editor.address = address;
        Ok(())
    }

    fn record_editor_change(
        &self,
        actor: &Session,
        kind: SecurityEventKind,
        port: u16,
    ) -> Result<(), AccessError> {
        self.record(
            SecurityEvent::new(kind, SOURCE)
                .field("principal", self.pseudonym(actor.principal())?)
                .field("port", u64::from(port)),
        )
    }
}
