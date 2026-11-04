//! Login of programs (ACC-10, ACC-11): a challenge the engine issues once,
//! which the program signs as a DSSE envelope with the key pair a
//! SecurityAdmin registered for it.

use crate::digest::Sha256Digest;
use crate::envelope::sign_envelope;
use crate::errors::SignError;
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
/// Unauthenticated callers can ask for challenges, so the table is bounded
/// and the oldest challenge is dropped when it is full.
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
    ) -> Result<Challenge, aws_lc_rs::error::Unspecified> {
        let mut nonce = [0u8; CHALLENGE_BYTES];
        SystemRandom::new().fill(&mut nonce)?;
        while self.open.len() >= MAX_OPEN_CHALLENGES {
            self.open.pop_front();
        }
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
        let age = now.signed_duration_since(open.issued);
        if age.num_seconds() > CHALLENGE_LIFETIME_SECONDS || age.num_seconds() < 0 {
            return ChallengeCheck::Expired;
        }
        ChallengeCheck::Accepted
    }
}
