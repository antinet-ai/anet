use super::*;
use anet_trust::{PeerAccount, PeerIdentity};

const ISSUED: &str = "3f9a0c5d7e1b2a4c6d8e0f112233445566778899aabbccddeeff001122334455";

fn over(entry: Entry) -> ConnectionInfo {
    ConnectionInfo {
        id: 1,
        peer: PeerIdentity {
            account: PeerAccount::Network {
                address: "192.0.2.7:4711".to_string(),
            },
            pid: None,
            network_address: None,
        },
        entry,
    }
}

fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        headers.append(*name, HeaderValue::from_str(value).unwrap());
    }
    headers
}

fn read(entry: Entry, pairs: &[(&'static str, &str)]) -> Result<Option<String>, String> {
    session_token(&over(entry), &headers(pairs)).map_err(|error| error.to_string())
}

/// CAR-1, CAR-4.
#[test]
fn a_placeholder_counts_as_no_key_where_the_system_names_the_account() {
    let bearer = format!("Bearer {ISSUED}");
    for entry in [Entry::OwnSocket, Entry::LocalPort] {
        for placeholder in [
            &[("authorization", "Bearer local")][..],
            &[("authorization", "Bearer sk-no-key-required")],
            &[("authorization", "Bearer")],
            &[("authorization", "Bearer "), ("x-api-key", "")],
            &[("x-api-key", "ollama")],
            &[("x-api-key", "one"), ("authorization", "Bearer two")],
            &[("x-api-key", "0123456789abcde")],
        ] {
            assert_eq!(read(entry, placeholder), Ok(None), "{placeholder:?}");
        }
        for real in [
            &[
                ("authorization", bearer.as_str()),
                ("x-api-key", "placeholder"),
            ][..],
            &[("authorization", "Bearer local"), ("x-api-key", ISSUED)],
            &[("authorization", bearer.as_str()), ("x-api-key", ISSUED)],
        ] {
            assert_eq!(read(entry, real), Ok(Some(ISSUED.to_string())), "{real:?}");
        }
    }
}

/// CAR-2: what can be a token is judged as one, damaged or not.
#[test]
fn what_can_be_a_token_is_never_passed_over() {
    let upper = ISSUED.to_uppercase();
    let quoted = format!("\"{ISSUED}\"");
    let spaced = format!(" '{ISSUED}'");
    for value in [ISSUED, &upper, &quoted, &spaced, &ISSUED[..16]] {
        let bearer = format!("Bearer {value}");
        assert!(
            matches!(
                read(Entry::OwnSocket, &[("authorization", &bearer)]),
                Ok(Some(_))
            ),
            "{value}"
        );
        assert!(
            matches!(read(Entry::LocalPort, &[("x-api-key", value)]), Ok(Some(_))),
            "{value}"
        );
    }
}

/// CAR-1: a token cannot go unseen behind a placeholder. CAR-4: another
/// scheme is no placeholder.
#[test]
fn a_repeated_header_and_another_scheme_are_refused() {
    let bearer = format!("Bearer {ISSUED}");
    let reversed: String = ISSUED.chars().rev().collect();
    for refused in [
        &[
            ("authorization", "Bearer local"),
            ("authorization", bearer.as_str()),
        ][..],
        &[("x-api-key", "local"), ("x-api-key", ISSUED)],
        &[("authorization", "Basic bG9jYWw6")],
        &[("authorization", "bearer local")],
        &[("authorization", bearer.as_str()), ("x-api-key", &reversed)],
    ] {
        assert!(read(Entry::OwnSocket, refused).is_err(), "{refused:?}");
    }
    let mut not_text = HeaderMap::new();
    not_text.insert("x-api-key", HeaderValue::from_bytes(b"\xff\xfe").unwrap());
    assert!(session_token(&over(Entry::OwnSocket), &not_text).is_err());
}

/// CAR-3.
#[test]
fn the_network_judges_every_value() {
    assert_eq!(
        read(Entry::Network, &[("authorization", "Bearer local")]),
        Ok(Some("local".to_string()))
    );
    assert_eq!(
        read(Entry::Network, &[("x-api-key", "local")]),
        Ok(Some("local".to_string()))
    );
    assert!(read(Entry::Network, &[("authorization", "Bearer")]).is_err());
    assert!(
        read(
            Entry::Network,
            &[("authorization", "Bearer one"), ("x-api-key", "two")]
        )
        .is_err()
    );
    assert_eq!(
        read(Entry::Network, &[("cookie", "anet_session=abc")]),
        Ok(Some("abc".to_string()))
    );
}
