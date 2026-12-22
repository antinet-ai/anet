//! Who may use an HTTP listener a command opens on this machine for another
//! program (specs/0171, CDA-9). Its port can be reached by every account and
//! by the pages of a browser, so a request has to show the key the command
//! gave that program, name the listener itself, and come from no page.

use crate::CliError;
use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use hyper::HeaderMap;
use hyper::header::{AUTHORIZATION, HOST, HeaderName, ORIGIN};
use std::net::SocketAddr;
use zeroize::Zeroizing;

/// 256 random bits in hexadecimal.
pub struct CallerKey(Zeroizing<String>);

impl CallerKey {
    pub fn random() -> Result<Self, CliError> {
        let mut bits = Zeroizing::new([0u8; 32]);
        SystemRandom::new()
            .fill(bits.as_mut_slice())
            .map_err(|_| CliError::Failed("the system's random source failed".to_string()))?;
        Ok(Self(Zeroizing::new(anet_trust::digest::encode_hex(
            bits.as_slice(),
        ))))
    }

    /// The key itself, for the one program it is made for. It is never
    /// printed, logged or passed as an argument.
    pub fn reveal(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CallerRefusal {
    #[error("the request names another host")]
    ForeignHost,
    #[error("the request comes from a web page")]
    WebPage,
    #[error("the request does not carry this listener's key")]
    NoKey,
}

pub struct CallerCheck {
    key: CallerKey,
    host: String,
}

impl CallerCheck {
    pub fn new(key: CallerKey, listener: SocketAddr) -> Self {
        Self {
            key,
            host: listener.to_string(),
        }
    }

    pub fn key(&self) -> &CallerKey {
        &self.key
    }

    pub fn check(&self, headers: &HeaderMap) -> Result<(), CallerRefusal> {
        if only_value(headers, HOST) != Some(self.host.as_bytes()) {
            return Err(CallerRefusal::ForeignHost);
        }
        if headers.contains_key(ORIGIN) {
            return Err(CallerRefusal::WebPage);
        }
        let shown = only_value(headers, AUTHORIZATION)
            .and_then(|value| value.strip_prefix(b"Bearer "))
            .ok_or(CallerRefusal::NoKey)?;
        verify_slices_are_equal(shown, self.key.reveal().as_bytes())
            .map_err(|_| CallerRefusal::NoKey)
    }
}

/// The value of a header sent once. Of two, another reader of the request
/// could take the one that was not checked.
fn only_value(headers: &HeaderMap, name: HeaderName) -> Option<&[u8]> {
    let mut values = headers.get_all(name).iter();
    match (values.next(), values.next()) {
        (Some(value), None) => Some(value.as_bytes()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check() -> CallerCheck {
        CallerCheck::new(
            CallerKey::random().unwrap(),
            "127.0.0.1:4711".parse().unwrap(),
        )
    }

    fn headers(pairs: &[(HeaderName, &str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.append(name, value.parse().unwrap());
        }
        headers
    }

    #[test]
    fn a_key_is_256_bits_and_never_the_same() {
        let (first, second) = (CallerKey::random().unwrap(), CallerKey::random().unwrap());
        assert_eq!(first.reveal().len(), 64);
        assert_ne!(first.reveal(), second.reveal());
    }

    #[test]
    fn only_the_program_that_was_given_the_key_passes() {
        let check = check();
        let right = format!("Bearer {}", check.key().reveal());
        let own = (HOST, "127.0.0.1:4711");
        assert_eq!(
            check.check(&headers(&[own.clone(), (AUTHORIZATION, &right)])),
            Ok(())
        );
        let shorter = &right[..right.len() - 1];
        for wrong in [
            vec![own.clone()],
            vec![own.clone(), (AUTHORIZATION, shorter)],
            vec![own.clone(), (AUTHORIZATION, check.key().reveal())],
            vec![own.clone(), (AUTHORIZATION, "Bearer ")],
            vec![
                own.clone(),
                (AUTHORIZATION, &right),
                (AUTHORIZATION, "Bearer another"),
            ],
        ] {
            assert_eq!(check.check(&headers(&wrong)), Err(CallerRefusal::NoKey));
        }
    }

    #[test]
    fn a_foreign_host_and_any_page_are_refused_with_the_right_key() {
        let check = check();
        let right = format!("Bearer {}", check.key().reveal());
        for host in ["evil.example:4711", "127.0.0.1", "localhost:4711", ""] {
            assert_eq!(
                check.check(&headers(&[(HOST, host), (AUTHORIZATION, &right)])),
                Err(CallerRefusal::ForeignHost),
                "{host}"
            );
        }
        for origin in ["http://127.0.0.1:4711", "null", "https://evil.example"] {
            assert_eq!(
                check.check(&headers(&[
                    (HOST, "127.0.0.1:4711"),
                    (ORIGIN, origin),
                    (AUTHORIZATION, &right),
                ])),
                Err(CallerRefusal::WebPage),
                "{origin}"
            );
        }
    }
}
