//! Login of programs (ACC-10, ACC-11): a challenge the engine issues once,
//! which the program signs as a DSSE envelope with the key pair a
//! SecurityAdmin registered for it.

use crate::digest::Sha256Digest;
use crate::envelope::sign_envelope;
use crate::errors::{AccessError, SignError};
use crate::keys::SignerKeyPair;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const LOGIN_PAYLOAD_TYPE: &str = "application/vnd.anet.login+json";
pub const CHALLENGE_BYTES: usize = 32;
pub const CHALLENGE_LIFETIME_SECONDS: i64 = 60;
/// Unauthenticated callers can ask for challenges, so the table is bounded.
/// When it is full of challenges still in their lifetime a new one is
/// refused: dropping a pending one would let anyone who asks fast enough
/// end every program's login in progress (specs/0144, LCF-26).
pub const MAX_OPEN_CHALLENGES: usize = 1024;

/// What the engine hands a program to sign.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Challenge {
    /// The nonce, standard base64.
    pub challenge: String,
    pub issued: DateTime<Utc>,
    pub log_id: Sha256Digest,
}

/// What the program signs: the challenge and its own name, so an envelope
/// cannot be replayed for another principal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoginPayload {
    #[serde(flatten)]
    pub challenge: Challenge,
    pub principal: String,
}

impl LoginPayload {
    pub fn new(challenge: Challenge, principal: impl Into<String>) -> Self {
        Self {
            challenge,
            principal: principal.into(),
        }
    }

    /// The signed envelope a program presents to `login_program`.
    pub fn sign(&self, signer: &SignerKeyPair) -> Result<Vec<u8>, SignError> {
        let payload = serde_json::to_vec(self).map_err(SignError::Serialize)?;
        sign_envelope(LOGIN_PAYLOAD_TYPE, &payload, signer)
    }

    pub(crate) fn nonce(&self) -> Option<[u8; CHALLENGE_BYTES]> {
        decode_nonce(&self.challenge.challenge)
    }
}

pub(crate) fn decode_nonce(text: &str) -> Option<[u8; CHALLENGE_BYTES]> {
    BASE64.decode(text).ok()?.try_into().ok()
}

struct OpenChallenge {
    nonce: [u8; CHALLENGE_BYTES],
    issued: DateTime<Utc>,
}

#[derive(Default)]
pub(crate) struct ChallengeTable {
    open: VecDeque<OpenChallenge>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ChallengeCheck {
    Accepted,
    Unknown,
    Expired,
}

impl ChallengeTable {
    pub(crate) fn issue(
        &mut self,
        now: DateTime<Utc>,
        log_id: Sha256Digest,
    ) -> Result<Challenge, AccessError> {
        self.open
            .retain(|open| check_age(open.issued, now) == ChallengeCheck::Accepted);
        if self.open.len() >= MAX_OPEN_CHALLENGES {
            return Err(AccessError::TooManyChallenges {
                open: self.open.len(),
            });
        }
        let mut nonce = [0u8; CHALLENGE_BYTES];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| AccessError::Random)?;
        self.open.push_back(OpenChallenge { nonce, issued: now });
        Ok(Challenge {
            challenge: BASE64.encode(nonce),
            issued: now,
            log_id,
        })
    }

    /// Takes the challenge out of the table whatever the outcome, so a
    /// nonce is tried at most once (ACC-10).
    pub(crate) fn take(
        &mut self,
        nonce: &[u8; CHALLENGE_BYTES],
        now: DateTime<Utc>,
    ) -> ChallengeCheck {
        let Some(index) = self.open.iter().position(|open| open.nonce == *nonce) else {
            return ChallengeCheck::Unknown;
        };
        let Some(open) = self.open.remove(index) else {
            return ChallengeCheck::Unknown;
        };
        check_age(open.issued, now)
    }
}

fn check_age(issued: DateTime<Utc>, now: DateTime<Utc>) -> ChallengeCheck {
    let age = now.signed_duration_since(issued);
    if age.num_seconds() > CHALLENGE_LIFETIME_SECONDS || age.num_seconds() < 0 {
        return ChallengeCheck::Expired;
    }
    ChallengeCheck::Accepted
}

#[cfg(test)]
mod tests {
    use super::*;

    /// specs/0144, LCF-26: a full table refuses a new challenge and keeps
    /// every pending one; once they expire there is room again.
    #[test]
    fn a_full_table_refuses_a_new_challenge_and_keeps_the_pending_ones() {
        let log_id = Sha256Digest::of_bytes(b"log");
        let issued = Utc::now();
        let mut table = ChallengeTable::default();
        let first = table.issue(issued, log_id).unwrap();
        for _ in 1..MAX_OPEN_CHALLENGES {
            table.issue(issued, log_id).unwrap();
        }
        let refused = table.issue(issued, log_id);
        assert!(
            matches!(
                refused,
                Err(AccessError::TooManyChallenges {
                    open: MAX_OPEN_CHALLENGES
                })
            ),
            "{refused:?}"
        );
        let first_nonce = decode_nonce(&first.challenge).unwrap();
        assert_eq!(table.take(&first_nonce, issued), ChallengeCheck::Accepted);

        let after_lifetime = issued + chrono::Duration::seconds(CHALLENGE_LIFETIME_SECONDS + 1);
        table.issue(after_lifetime, log_id).unwrap();
        assert_eq!(table.open.len(), 1);
    }
}
