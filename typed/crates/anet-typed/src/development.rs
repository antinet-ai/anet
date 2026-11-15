//! The development switch (specs/0046, TYP-8). Until the specs that put `anet-typed` behind
//! `anet serve` are done, it pulls models over the network, listens without authentication and
//! updates itself from a downloaded script, so nothing that listens or reaches the network runs
//! unless the environment says this is a development machine.

use anyhow::{Result, bail};

pub const DEVELOPMENT_VARIABLE: &str = "ANET_TYPED_DEVELOPMENT";

/// Refuses to go on unless `ANET_TYPED_DEVELOPMENT=1`. `what` names the refused action.
pub fn require_development_switch(what: &str) -> Result<()> {
    check(std::env::var(DEVELOPMENT_VARIABLE).ok().as_deref(), what)
}

fn check(value: Option<&str>, what: &str) -> Result<()> {
    if value == Some("1") {
        return Ok(());
    }
    bail!(
        "{what} is refused: anet-typed is a development build (specs/0046) that pulls models over the \
         network and serves without authentication; set {DEVELOPMENT_VARIABLE}=1 to run it on a \
         development machine"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_switch_lets_it_run() {
        assert!(check(Some("1"), "serving").is_ok());
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("true"),
            Some("yes"),
            Some(" 1"),
        ] {
            let error = check(value, "serving").unwrap_err().to_string();
            assert!(error.starts_with("serving is refused"), "{error}");
            assert!(error.contains("ANET_TYPED_DEVELOPMENT=1"), "{error}");
            assert!(error.contains("specs/0046"), "{error}");
        }
    }
}
