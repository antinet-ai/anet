//! Bindings from the operating-system account of a connecting process to a
//! program principal (specs/0015, SRV-4 and SRV-5), so a program in another
//! process is identified by what the kernel says about it and holds no
//! secret of its own.

use crate::digest::Sha256Digest;
use crate::errors::AccessError;
use serde::{Deserialize, Serialize};
use std::fmt;

const BINDINGS_FORMAT_VERSION: u32 = 1;

/// The account a connecting process runs as, as the operating system
/// reports it on the local socket or named pipe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "os", rename_all = "lowercase")]
pub enum PeerAccount {
    Unix {
        uid: u32,
    },
    Windows {
        sid: String,
    },
    /// A peer on the network listener (specs/0035, NET-3): its remote
    /// address and no operating-system identity, so no binding names it and
    /// it is never written or read as one.
    #[serde(skip)]
    Network {
        address: String,
    },
}

impl fmt::Display for PeerAccount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PeerAccount::Unix { uid } => write!(formatter, "unix uid {uid}"),
            PeerAccount::Windows { sid } => write!(formatter, "windows sid {sid}"),
            PeerAccount::Network { address } => write!(formatter, "network {address}"),
        }
    }
}

/// What the operating system says about a connecting process, read before
/// any byte of the connection (SRV-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerIdentity {
    pub account: PeerAccount,
    pub pid: Option<u32>,
}

/// A SecurityAdmin's rule: connections from `account` are the program
/// `principal`. With `executable_sha256` set, the connecting process's
/// executable must hash to it as well.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub principal: String,
    pub account: PeerAccount,
    pub executable_sha256: Option<Sha256Digest>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BindingTable {
    format_version: u32,
    bindings: Vec<Binding>,
}

impl BindingTable {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let table: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        if table.format_version != BINDINGS_FORMAT_VERSION {
            return Err(format!(
                "format version {} is not {BINDINGS_FORMAT_VERSION}",
                table.format_version
            ));
        }
        Ok(table)
    }

    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec_pretty(&Self {
            format_version: BINDINGS_FORMAT_VERSION,
            bindings: self.bindings.clone(),
        })
    }

    pub(crate) fn get(&self, account: &PeerAccount) -> Option<&Binding> {
        self.bindings
            .iter()
            .find(|binding| binding.account == *account)
    }

    /// Replaces any binding of the same account.
    pub(crate) fn set(&mut self, binding: Binding) {
        self.bindings
            .retain(|existing| existing.account != binding.account);
        self.bindings.push(binding);
    }

    pub(crate) fn remove(&mut self, account: &PeerAccount) -> Result<Binding, AccessError> {
        let position = self
            .bindings
            .iter()
            .position(|binding| binding.account == *account)
            .ok_or_else(|| AccessError::UnknownBinding(account.to_string()))?;
        Ok(self.bindings.remove(position))
    }

    pub(crate) fn all(&self) -> Vec<Binding> {
        self.bindings.clone()
    }
}
