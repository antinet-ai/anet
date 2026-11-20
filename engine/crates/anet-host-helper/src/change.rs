//! The host changes the helper knows (specs/0039, HHL-2), and the checks
//! every value passes before any command sees it.

use crate::HelperError;
use crate::config::HelperConfig;
use serde::{Deserialize, Serialize};
use std::net::Ipv4Addr;

/// The largest request the helper reads.
pub const MAX_REQUEST_BYTES: usize = 4096;
/// 2020-01-01T00:00:00Z and 2100-01-01T00:00:00Z.
const EARLIEST_TIME: i64 = 1_577_836_800;
const LATEST_TIME: i64 = 4_102_444_800;
const MAX_DNS_SERVERS: usize = 3;
const MAX_REASON_CHARS: usize = 64;

/// One host change. Addresses travel as text and are parsed as four decimal
/// octets, so nothing but an address reaches a command line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "change", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostChange {
    Address {
        interface: String,
        dhcp: bool,
        address: Option<String>,
        prefix: Option<u8>,
        gateway: Option<String>,
    },
    Dns {
        interface: String,
        servers: Vec<String>,
    },
    Time {
        unix_seconds: i64,
    },
    Reboot {
        reason: String,
    },
    Output {
        pin: u32,
        high: bool,
    },
}

/// An address change with every value checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticAddress {
    pub address: Ipv4Addr,
    pub prefix: u8,
    pub gateway: Option<Ipv4Addr>,
}

/// The helper's answer: success, or why the change did not happen.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostAnswer {
    pub ok: bool,
    pub error: Option<String>,
}

impl HostChange {
    /// A short name for records.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Address { .. } => "address",
            Self::Dns { .. } => "dns",
            Self::Time { .. } => "time",
            Self::Reboot { .. } => "reboot",
            Self::Output { .. } => "output",
        }
    }

    /// Parses one request, refusing anything over the size bound or with
    /// fields this type does not define.
    pub fn parse(bytes: &[u8]) -> Result<Self, HelperError> {
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(HelperError::Refused(format!(
                "a request is larger than {MAX_REQUEST_BYTES} bytes"
            )));
        }
        serde_json::from_slice(bytes).map_err(|error| {
            HelperError::Refused(format!("the request is not a host change: {error}"))
        })
    }

    /// Checks every value against its form and against what the site
    /// allowed (HHL-2, HHL-3).
    pub fn check(&self, config: &HelperConfig) -> Result<(), HelperError> {
        match self {
            Self::Address { interface, .. } => {
                config.allow_interface(interface)?;
                self.static_address().map(|_| ())
            }
            Self::Dns { interface, servers } => {
                config.allow_interface(interface)?;
                if servers.is_empty() || servers.len() > MAX_DNS_SERVERS {
                    return Err(HelperError::Refused(format!(
                        "between 1 and {MAX_DNS_SERVERS} DNS servers are needed"
                    )));
                }
                for server in servers {
                    parse_ipv4(server)?;
                }
                Ok(())
            }
            Self::Time { unix_seconds } => {
                config.allow_time()?;
                if !(EARLIEST_TIME..=LATEST_TIME).contains(unix_seconds) {
                    return Err(HelperError::Refused(
                        "the time is outside 2020 to 2100".to_string(),
                    ));
                }
                Ok(())
            }
            Self::Reboot { reason } => {
                config.allow_reboot()?;
                if reason.is_empty()
                    || reason.chars().count() > MAX_REASON_CHARS
                    || !reason.chars().all(|ch| ch == ' ' || ch.is_ascii_graphic())
                {
                    return Err(HelperError::Refused(format!(
                        "a reboot reason is 1 to {MAX_REASON_CHARS} printable characters"
                    )));
                }
                Ok(())
            }
            Self::Output { pin, .. } => config.allow_output(*pin),
        }
    }

    /// The checked static address of an `Address` change, or `None` for
    /// DHCP; an address change must give either.
    pub fn static_address(&self) -> Result<Option<StaticAddress>, HelperError> {
        let Self::Address {
            dhcp,
            address,
            prefix,
            gateway,
            ..
        } = self
        else {
            return Ok(None);
        };
        match (dhcp, address, prefix) {
            (true, None, None) if gateway.is_none() => Ok(None),
            (false, Some(address), Some(prefix)) => {
                if !(1..=32).contains(prefix) {
                    return Err(HelperError::Refused("a prefix is from 1 to 32".to_string()));
                }
                Ok(Some(StaticAddress {
                    address: parse_ipv4(address)?,
                    prefix: *prefix,
                    gateway: gateway.as_deref().map(parse_ipv4).transpose()?,
                }))
            }
            _ => Err(HelperError::Refused(
                "an address change is DHCP alone, or a static address with its prefix".to_string(),
            )),
        }
    }
}

/// Four decimal octets with no leading zeros, and not the unspecified,
/// broadcast, loopback or multicast address.
pub fn parse_ipv4(text: &str) -> Result<Ipv4Addr, HelperError> {
    let refused = || HelperError::Refused(format!("{text:?} is not one usable IPv4 address"));
    let octets: Vec<&str> = text.split('.').collect();
    if octets.len() != 4
        || octets.iter().any(|octet| {
            octet.is_empty()
                || octet.len() > 3
                || !octet.bytes().all(|byte| byte.is_ascii_digit())
                || (octet.len() > 1 && octet.starts_with('0'))
        })
    {
        return Err(refused());
    }
    let address: Ipv4Addr = text.parse().map_err(|_| refused())?;
    if address.is_unspecified()
        || address.is_broadcast()
        || address.is_loopback()
        || address.is_multicast()
    {
        return Err(refused());
    }
    Ok(address)
}
