//! ACC-8: a login to a locked principal is refused before its password is
//! hashed, so a guesser cannot keep the hashing lock busy. Counted, since a
//! busy machine makes any time limit wrong.

use super::passwords::HASHES_COMPUTED;
use super::{AccessConfig, AccessControl, Password};
use crate::errors::AccessError;
use crate::security_log::{SecurityLog, SecurityLogConfig};
use crate::{SiteKey, store};

const ADMIN: &str = "admin";
const ADMIN_PASSWORD: &str = "correct horse battery staple";

fn hashes_in(login: impl FnOnce() -> Result<super::Session, AccessError>) -> u32 {
    let before = HASHES_COMPUTED.get();
    assert!(matches!(login(), Err(AccessError::LoginRefused)));
    HASHES_COMPUTED.get() - before
}

#[test]
fn a_locked_login_is_refused_without_hashing() {
    let workspace = anet_test_support::private_temp_dir();
    let root = workspace.path().canonicalize().unwrap();
    let (access, log) = (root.join("access"), root.join("log"));
    store::create_private_folder(&access).unwrap();
    store::create_private_folder(&log).unwrap();
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log)).unwrap();
    let control = AccessControl::create(
        AccessConfig::new(&access, SiteKey::generate().unwrap(), log),
        ADMIN,
        &Password::new(ADMIN_PASSWORD),
    )
    .unwrap();

    let wrong = Password::new("not the password at all");
    for _ in 0..5 {
        assert_eq!(hashes_in(|| control.login_person(ADMIN, &wrong)), 1);
    }
    let right = Password::new(ADMIN_PASSWORD);
    assert_eq!(hashes_in(|| control.login_person(ADMIN, &right)), 0);
}
