//! The screen's connection to the service and who it acts as (specs/0199,
//! TSC-16, TSC-40, TSC-41): one connection at a time, signed in as a person
//! where the screen was opened with `--as`, and never signed in again once
//! that person is signed out.

use super::state::Site;
use crate::{Options, service_control};
use antinet::{AntinetError, Client, ConnectOptions};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zeroize::Zeroizing;

/// Who the screen acts as: the account's own session, or a person of an
/// enterprise site who gave the password once (TSC-16).
#[derive(Clone)]
pub struct Session {
    options: Arc<Options>,
    /// Held in memory until the person is signed out, then dropped, which
    /// overwrites it.
    password: Arc<std::sync::Mutex<Option<Arc<Zeroizing<String>>>>>,
}

impl Session {
    pub fn new(options: Options, password: Option<Zeroizing<String>>) -> Self {
        Self {
            options: Arc::new(options),
            password: Arc::new(std::sync::Mutex::new(password.map(Arc::new))),
        }
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The password the person gave, for the chat the screen opens; `None`
    /// once the person is signed out.
    pub fn password(&self) -> Option<Arc<Zeroizing<String>>> {
        self.password
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn forget_the_password(&self) {
        self.password
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
    }

    pub(super) fn is_a_person(&self) -> bool {
        self.options.person.is_some()
    }

    /// A connection, signed in where the screen was opened as a person.
    /// The error says whether the password had been sent when it failed:
    /// from then on any failure is final (TSC-41), since what the service
    /// made of the sign-in is not known.
    pub(super) async fn connect(&self) -> Result<Client, (AntinetError, PasswordSent)> {
        let not_sent = |error| (error, PasswordSent(false));
        let socket = self
            .options
            .socket()
            .map_err(|error| not_sent(AntinetError::Answer(error.to_string())))?;
        let mut client = Client::connect(&ConnectOptions {
            socket: Some(socket),
            ..ConnectOptions::default()
        })
        .await
        .map_err(not_sent)?;
        if let Some(person) = &self.options.person {
            let password = self.password().ok_or_else(|| {
                not_sent(AntinetError::Request(format!(
                    "{person} is signed out of this screen"
                )))
            })?;
            client
                .login(person, password.as_str())
                .await
                .map_err(|error| (error, PasswordSent(true)))?;
        }
        Ok(client)
    }
}

/// Whether a person's password had been sent when a connection failed.
#[derive(Clone, Copy)]
pub(super) struct PasswordSent(pub(super) bool);

/// One connection to the service, opened when it is first needed and
/// again after it broke. Whoever holds the lock has the connection to
/// itself for one request.
pub(super) struct Link {
    pub(super) session: Session,
    pub(super) client: tokio::sync::Mutex<Option<Client>>,
    /// Set once a person's sign-in was refused or the session has ended:
    /// from then on nothing is sent and no sign-in is tried again, since a
    /// second try can lock the account and would undo an administrator's
    /// ending of the session (TSC-41).
    signed_out: Arc<AtomicBool>,
}

impl Link {
    pub(super) fn new(session: Session, signed_out: Arc<AtomicBool>) -> Self {
        Self {
            session,
            client: tokio::sync::Mutex::new(None),
            signed_out,
        }
    }

    pub(super) fn is_signed_out(&self) -> bool {
        self.signed_out.load(Ordering::Relaxed)
    }

    /// From here on nothing is sent and the password is gone.
    pub(super) fn sign_out(&self) {
        self.signed_out.store(true, Ordering::Relaxed);
        self.session.forget_the_password();
    }

    /// Whether `error` ends a person's session for good: any failure once
    /// the password was sent, or the answer that the session is no more.
    pub(super) fn signs_out(&self, error: &AntinetError, password: PasswordSent) -> bool {
        self.session.is_a_person() && (password.0 || error.status() == Some(401))
    }

    /// Why the service could not be asked: no site, no service, a person
    /// who is signed out, or its refusal.
    pub(super) fn site_after(&self, error: &AntinetError, password: PasswordSent) -> Site {
        if self.signs_out(error, password) {
            self.sign_out();
            return Site::SignedOut(match error {
                AntinetError::Refused { message, .. } => message.clone(),
                other => other.to_string(),
            });
        }
        match error {
            AntinetError::Connect { .. } => {
                match service_control::no_site_here(self.session.options()) {
                    Ok(true) => Site::None,
                    Ok(false) => Site::ServiceStopped,
                    Err(error) => Site::Failing(error.to_string()),
                }
            }
            other => Site::Failing(other.to_string()),
        }
    }
}
