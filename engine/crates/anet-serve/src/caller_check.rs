//! Who may use an HTTP listener opened on this machine for one program: a
//! coding agent (specs/0171, CDA-9) or an editor (specs/0172, FIM-39). Its
//! port can be reached by every account and by the pages of a browser, so a
//! request has to show the key made for that program, name the listener
//! itself, and come from no page.

use crate::errors::ServeError;
use anet_trust::Sha256Digest;
use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use axum::http::HeaderMap;
use axum::http::header::{AUTHORIZATION, HOST, HeaderName, ORIGIN};
use std::net::SocketAddr;
use zeroize::Zeroizing;

/// 256 random bits in hexadecimal.
pub struct CallerKey(Zeroizing<String>);

impl CallerKey {
    pub fn random() -> Result<Self, ServeError> {
        let mut bits = Zeroizing::new([0u8; 32]);
        SystemRandom::new()
            .fill(bits.as_mut_slice())
            .map_err(|_| ServeError::Engine("the random source failed".to_string()))?;
        Ok(Self(Zeroizing::new(anet_trust::digest::encode_hex(
            bits.as_slice(),
        ))))
    }

    /// The key itself, for the one program it is made for. It is never
    /// logged or passed as an argument.
    pub fn reveal(&self) -> &str {
        &self.0
    }

    pub fn sha256(&self) -> Sha256Digest {
        Sha256Digest::of_bytes(self.0.as_bytes())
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
    key_sha256: Sha256Digest,
    host: String,
}

impl CallerCheck {
    pub fn new(key_sha256: Sha256Digest, listener: SocketAddr) -> Self {
        Self {
            key_sha256,
            host: listener.to_string(),
        }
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
        verify_slices_are_equal(
            Sha256Digest::of_bytes(shown).as_bytes(),
            self.key_sha256.as_bytes(),
        )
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

    fn check() -> (CallerKey, CallerCheck) {
        let key = CallerKey::random().unwrap();
        let check = CallerCheck::new(key.sha256(), "127.0.0.1:4711".parse().unwrap());
        (key, check)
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
        let (key, check) = check();
        let right = format!("Bearer {}", key.reveal());
        let own = (HOST, "127.0.0.1:4711");
        assert_eq!(
            check.check(&headers(&[own.clone(), (AUTHORIZATION, &right)])),
            Ok(())
        );
        let shorter = &right[..right.len() - 1];
        for wrong in [
            vec![own.clone()],
            vec![own.clone(), (AUTHORIZATION, shorter)],
            vec![own.clone(), (AUTHORIZATION, key.reveal())],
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
        let (key, check) = check();
        let right = format!("Bearer {}", key.reveal());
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
