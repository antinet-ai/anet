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
    /// A peer on the network listener whose client certificate verified
    /// against the listener's one client authority (specs/0118, PCC-1,
    /// PCC-3): the SHA-256 of that authority certificate's DER.
    #[serde(rename = "client-authority")]
    ClientAuthority {
        authority: Sha256Digest,
    },
}

impl fmt::Display for PeerAccount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PeerAccount::Unix { uid } => write!(formatter, "unix uid {uid}"),
            PeerAccount::Windows { sid } => write!(formatter, "windows sid {sid}"),
            PeerAccount::Network { address } => write!(formatter, "network {address}"),
            PeerAccount::ClientAuthority { authority } => {
                write!(formatter, "client authority {authority}")
            }
        }
    }
}

impl PeerAccount {
    /// The account this process runs as, as a connecting process of it
    /// would be seen.
    pub fn current() -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            Ok(PeerAccount::Unix {
                uid: rustix::process::geteuid().as_raw(),
            })
        }
        #[cfg(windows)]
        {
            Ok(PeerAccount::Windows {
                sid: crate::windows_security::current_account_sid()?,
            })
        }
    }
}

/// What the operating system says about a connecting process, read before
/// any byte of the connection (SRV-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerIdentity {
    pub account: PeerAccount,
    pub pid: Option<u32>,
    /// The remote address of a network peer, recorded pseudonymised with
    /// its login (specs/0118, PCC-8); none on the local socket or pipe.
    pub network_address: Option<String>,
}

/// The SHA-256 of the one certificate a client authority file holds
/// (specs/0118, PCC-2, PCC-3). Anything else in the file, a second
/// certificate or a key included, refuses it.
pub fn client_authority_digest(pem: &[u8]) -> Result<Sha256Digest, String> {
    use rustls_pki_types::pem::{PemObject, SectionKind};
    let mut certificate = None;
    for section in <(SectionKind, Vec<u8>) as PemObject>::pem_slice_iter(pem) {
        let (kind, der) =
            section.map_err(|error| format!("the client authority is not PEM: {error}"))?;
        if kind != SectionKind::Certificate {
            return Err(format!(
                "the client authority file holds a {kind:?} section; it may hold one certificate only"
            ));
        }
        if certificate.replace(der).is_some() {
            return Err(
                "the client authority file holds more than one certificate; it may hold one only"
                    .to_string(),
            );
        }
    }
    let der = certificate.ok_or("the client authority file holds no certificate")?;
    Ok(Sha256Digest::of_bytes(&der))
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

#[derive(Clone, Default, Serialize, Deserialize)]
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

    /// Takes out every binding naming `principal`, so a principal created
    /// later under the same name is never logged in by a binding made for
    /// the one removed (specs/0144, LCF-26).
    pub(crate) fn remove_of_principal(&mut self, principal: &str) -> Vec<Binding> {
        let (removed, kept) = self
            .bindings
            .drain(..)
            .partition(|binding| binding.principal == principal);
        self.bindings = kept;
        removed
    }

    pub(crate) fn all(&self) -> Vec<Binding> {
        self.bindings.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AUTHORITY: &[u8] = include_bytes!("../../fuzz/seeds/access_store/client-authority.pem");
    const AUTHORITY_DER_SHA256: &str =
        "ec5fe8d498ead94b9f915eddce24b244e9614c3cb6e016c3b13ed35122221682";

    /// specs/0118, PCC-2, PCC-3: the digest is of the one certificate's DER,
    /// and anything but exactly one certificate is refused.
    #[test]
    fn a_client_authority_file_holds_one_certificate() {
        let digest = client_authority_digest(AUTHORITY).unwrap();
        assert_eq!(digest.to_string(), AUTHORITY_DER_SHA256);

        let twice = [AUTHORITY, AUTHORITY].concat();
        assert!(
            client_authority_digest(&twice)
                .unwrap_err()
                .contains("more than one")
        );
        assert!(
            client_authority_digest(b"")
                .unwrap_err()
                .contains("no certificate")
        );
        let with_key = [
            AUTHORITY,
            b"-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEIA==\n-----END PRIVATE KEY-----\n",
        ]
        .concat();
        assert!(client_authority_digest(&with_key).is_err());
    }

    #[test]
    fn a_client_authority_binding_round_trips() {
        let authority = client_authority_digest(AUTHORITY).unwrap();
        let mut table = BindingTable::default();
        table.set(Binding {
            principal: "cnet-gateway".to_string(),
            account: PeerAccount::ClientAuthority { authority },
            executable_sha256: None,
        });
        let read = BindingTable::from_bytes(&table.to_bytes().unwrap()).unwrap();
        let account = PeerAccount::ClientAuthority { authority };
        assert_eq!(read.get(&account).unwrap().principal, "cnet-gateway");
        let seed = include_bytes!("../../fuzz/seeds/access_store/bindings-client-authority.json");
        assert!(
            BindingTable::from_bytes(seed)
                .unwrap()
                .get(&account)
                .is_some()
        );
    }
}
